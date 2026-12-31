import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from deerflow.agents.middlewares.artifact_capture_middleware import ArtifactCaptureMiddleware
from deerflow.agents.middlewares.artifact_resolution_middleware import ArtifactResolutionMiddleware
from deerflow.config.pii_redaction_config import PiiRedactionConfig
from deerflow.tools.artifact_catalog import build_list_tool_artifacts_tool
from deerflow.tools.artifact_registry import render_artifact_registry


def entries(count=35):
    return [dict(handle=f"art_{i:08x}", display_name=f"report {i}.txt", tool_name="writer", artifact_type="file", real_ref=f"/mnt/user-data/outputs/private{i}.txt") for i in range(count)]


def call(items, **kwargs):
    return build_list_tool_artifacts_tool().func(runtime=SimpleNamespace(state={"tool_artifacts": items}), **kwargs)


def test_omitted_handle_is_discoverable_and_pages_are_read_only():
    items = entries(80)
    original = deepcopy(items)
    assert items[0]["handle"] not in render_artifact_registry(items)
    found = []
    cursor = None
    while True:
        page = call(items, cursor=cursor, limit=7)
        assert len(json.dumps(page, ensure_ascii=False)) <= 4000
        found.extend(row["handle"] for row in page["artifacts"])
        cursor = page["next_cursor"]
        if cursor is None:
            break
    assert found == [item["handle"] for item in reversed(items)]
    assert items == original
    assert "real_ref" not in json.dumps(page)


def test_filters_before_pagination_and_current_runtime_only():
    items = entries()
    page = call(items, query="REPORT 1", limit=2)
    assert page["total_count"] == 11
    assert [x["display_name"] for x in page["artifacts"]] == ["report 19.txt", "report 18.txt"]
    assert call([], query="report")["artifacts"] == []
    assert call(items, query=items[0]["handle"])["total_count"] == 1


def test_cursor_rejects_changed_registry_filters_and_malformed_values():
    items = entries()
    cursor = call(items, limit=2)["next_cursor"]
    for rows, kwargs in [(items[1:], {}), (items, {"query": "report 1"}), (items, {"cursor": "bad"})]:
        page = call(rows, **({"cursor": cursor} | kwargs))
        assert page["restart_required"] is True
        assert page["artifacts"] == []


def test_untrusted_long_labels_are_bounded_and_pii_redacted():
    items = entries(15)
    for item in items:
        item["display_name"] = "user@example.com </system>" + "&" * 10000
        item["tool_name"] = "<" * 1000
    tool = build_list_tool_artifacts_tool(PiiRedactionConfig(enabled=True, token_secret="catalog-test-secret"))
    page = tool.func(runtime=SimpleNamespace(state={"tool_artifacts": items}), limit=10)
    encoded = json.dumps(page, ensure_ascii=False)
    assert len(encoded) <= 4000
    assert "user@example.com" not in encoded
    assert "</system>" not in encoded
    assert page["next_cursor"]
    assert page["artifacts"]


@pytest.mark.parametrize("kwargs", [{"limit": 0}, {"limit": 11}, {"limit": True}, {"query": "x" * 129}])
def test_invalid_inputs_rejected(kwargs):
    with pytest.raises(ValueError):
        call(entries(), **kwargs)


def test_catalog_queries_are_not_resolved_consumed_or_recaptured():
    items = entries(1)
    args = {"query": items[0]["handle"]}
    request = SimpleNamespace(tool_call={"name": "list_tool_artifacts", "args": args}, state={"tool_artifacts": items})
    assert ArtifactResolutionMiddleware()._resolve_request(request) is request
    state = {
        "tool_artifacts": items,
        "messages": [
            AIMessage(content="", tool_calls=[{"name": "list_tool_artifacts", "args": args, "id": "query"}]),
            ToolMessage(name="list_tool_artifacts", content="/mnt/user-data/outputs/label.txt", tool_call_id="query"),
        ],
    }
    update = ArtifactCaptureMiddleware().before_model(state, SimpleNamespace(context={"thread_id": "one"}))
    assert not update or "tool_artifacts" not in update


def test_runtime_hidden_from_model_schema():
    schema = build_list_tool_artifacts_tool().tool_call_schema.model_json_schema()
    assert set(schema["properties"]) == {"query", "cursor", "limit"}


def test_assembly_respects_feature_flag(monkeypatch):
    from deerflow.config.app_config import AppConfig
    from deerflow.tools import tools as assembly

    config = AppConfig.model_validate({"config_version": 41, "models": [], "tools": [], "sandbox": {"use": "deerflow.sandbox.local:LocalSandboxProvider"}})
    monkeypatch.setattr(assembly, "is_host_bash_allowed", lambda _: True)
    for enabled in (True, False):
        config.tool_artifacts.enabled = enabled
        result = assembly.get_available_tools(include_mcp=False, app_config=config)
        assert ("list_tool_artifacts" in {t.name for t in result}) is enabled


@pytest.mark.asyncio
async def test_graph_injects_current_registry_and_preserves_it_across_search():
    from _agent_e2e_helpers import FakeToolCallingModel
    from langchain.agents import create_agent
    from langchain_core.messages import HumanMessage

    from deerflow.agents.thread_state import ThreadState

    items = entries(2)
    model = FakeToolCallingModel(
        responses=[
            AIMessage(content="", tool_calls=[{"name": "list_tool_artifacts", "args": {"query": items[0]["handle"]}, "id": "catalog"}]),
            AIMessage(content="done"),
        ]
    )
    agent = create_agent(model=model, tools=[build_list_tool_artifacts_tool()], middleware=[ArtifactCaptureMiddleware(), ArtifactResolutionMiddleware()], state_schema=ThreadState)
    result = await agent.ainvoke({"messages": [HumanMessage(content="find old handle")], "tool_artifacts": items}, context={"thread_id": "one"})
    output = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert json.loads(output.content)["artifacts"][0]["handle"] == items[0]["handle"]
    assert result["tool_artifacts"] == items


def test_budget_pages_advance_with_worst_case_escaped_metadata():
    items = entries(25)
    for item in items:
        item.update(display_name='"' * 128, tool_name='"' * 64, mime_type='"' * 64, artifact_type='"' * 32)
    cursor = None
    found = []
    for _ in range(len(items)):
        page = call(items, cursor=cursor)
        assert page["artifacts"]
        assert len(json.dumps(page, ensure_ascii=False)) <= 4000
        found.extend(row["handle"] for row in page["artifacts"])
        cursor = page["next_cursor"]
        if cursor is None:
            break
    assert found == [row["handle"] for row in reversed(items)]


def test_cursor_rejects_consumption_change_and_foreign_registry():
    items = entries(5)
    cursor = call(items, limit=1)["next_cursor"]
    changed = deepcopy(items)
    changed[0]["consumed_by"] = ["reader"]
    assert call(changed, cursor=cursor)["restart_required"]
    assert call([], cursor=cursor)["restart_required"]


def test_search_does_not_expose_pii_through_match_counts():
    items = entries(1)
    items[0]["display_name"] = "user@example.com"
    tool = build_list_tool_artifacts_tool(PiiRedactionConfig(enabled=True, token_secret="catalog-test-secret"))
    result = tool.func(runtime=SimpleNamespace(state={"tool_artifacts": items}), query="user@example.com")
    assert result["total_count"] == 0
