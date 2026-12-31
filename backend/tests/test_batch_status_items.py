"""Bounded, owner-scoped batch item queries through the lead-agent tool."""

import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
import pytest_asyncio

from deerflow.config.database_config import DatabaseConfig
from deerflow.config.subagent_batches_config import SubagentBatchesConfig
from deerflow.config.subagent_runtime_config import SubagentRuntimeConfig
from deerflow.persistence.engine import close_engine, get_session_factory, init_engine_from_config
from deerflow.persistence.subagent_batches import SubagentBatchRepository
from deerflow.subagents.batch_service import SubagentBatchService
from deerflow.tools.builtins.batch_task_tool import bind_batch_tools


@pytest_asyncio.fixture
async def batch_query(tmp_path):
    await init_engine_from_config(DatabaseConfig(backend="sqlite", sqlite_dir=str(tmp_path)))
    try:
        repo = SubagentBatchRepository(get_session_factory())
        await repo.create_batch(
            batch_id="batch-query",
            user_id="user-1",
            thread_id="thread-1",
            run_id="run-1",
            tool_call_id="call-1",
            submission_key="query-test",
            title="Query test",
            subagent_type="general-purpose",
            items=[{"key": f"item-{i}", "prompt": "Private prompt"} for i in range(5)],
            max_live_items=5,
            max_running_items=5,
            max_attempts=1,
            execution_spec={},
        )
        now = datetime.now(UTC)
        items = await repo.claim_items(now=now, lease_owner="worker", lease_seconds=60, limit=5)
        for i, item in enumerate(items):
            await repo.finalize_item(
                item["id"],
                lease_owner="worker",
                succeeded=i % 2 == 0,
                result="Private result",
                result_preview="Private preview",
                result_truncated=False,
                error="x" * 501 if i == 1 else "Failed",
                stop_reason=None,
                token_usage=None,
                model_name=None,
                completed_at=now,
                acceptance_verdict={
                    "source": "acceptance_checklist",
                    "requirement": "delegation_acceptance_criteria",
                    "all_hold": False,
                    "unchecked": ["Review correctness"],
                    "leaves": [
                        {"criterion": "file:result exists", "family": "file_exists", "checked": True, "holds": False, "detail": "Missing"},
                        {"criterion": "Review correctness", "family": "undecidable", "checked": False, "holds": False, "detail": "UNVERIFIED"},
                    ],
                }
                if i == 0
                else None,
            )
        service = SubagentBatchService(
            repository=repo,
            config=SubagentBatchesConfig(),
            runtime_config=SubagentRuntimeConfig(),
        )
        status_tool = {tool.name: tool for tool in bind_batch_tools(service)}["batch_status"]
        runtime = SimpleNamespace(context={"user_id": "user-1"}, config={}, state={})
        yield status_tool, runtime, repo
    finally:
        await close_engine()


@pytest.mark.asyncio
async def test_failed_items_are_filtered_before_pagination_and_bounded(batch_query):
    status_tool, runtime, _repo = batch_query
    result = await status_tool.coroutine(runtime=runtime, batch_id="batch-query", item_status="failed", limit=1)
    page = json.loads(result)
    assert page["counts"]["failed"] == 2
    assert page["items"] == [
        {
            "key": "item-1",
            "status": "failed",
            "error": "x" * 497 + "...",
            "error_truncated": True,
            "acceptance": None,
        }
    ]
    assert page["has_more"] is True
    assert page["next_offset"] == 1
    assert "Private" not in result
    last = json.loads(await status_tool.coroutine(runtime=runtime, batch_id="batch-query", item_status="failed", offset=1, limit=1))
    assert last["items"][0]["key"] == "item-3"
    assert last["items"][0]["error"] == "Failed"
    assert last["has_more"] is False
    assert last["next_offset"] is None


@pytest.mark.asyncio
async def test_default_snapshot_and_acceptance_are_independent_of_execution(batch_query):
    status_tool, runtime, _repo = batch_query
    default = json.loads(await status_tool.coroutine(runtime=runtime, batch_id="batch-query"))
    assert set(default) == {"batch_id", "status", "total_items", "counts"}
    assert default["total_items"] == 5
    page = json.loads(await status_tool.coroutine(runtime=runtime, batch_id="batch-query", item_status="succeeded"))
    assert [item["key"] for item in page["items"]] == ["item-0", "item-2", "item-4"]
    assert page["items"][0]["acceptance"] == {"all_hold": False, "total": 2, "checked": 1, "holds": 0}
    assert page["items"][1]["acceptance"] is None
    assert page["items"][0]["error"] is None
    assert page["items"][0]["error_truncated"] is False


@pytest.mark.asyncio
async def test_other_owner_and_missing_batch_are_indistinguishable(batch_query):
    status_tool, runtime, _repo = batch_query
    runtime.context["user_id"] = "user-2"
    assert await status_tool.coroutine(runtime=runtime, batch_id="batch-query", item_status="failed") == "Batch not found."
    runtime.context["user_id"] = "user-1"
    assert await status_tool.coroutine(runtime=runtime, batch_id="missing", item_status="failed") == "Batch not found."


@pytest.mark.asyncio
async def test_empty_pages_do_not_invent_a_continuation(batch_query):
    status_tool, runtime, _repo = batch_query
    for status, offset in [("failed", 2), ("running", 0), ("cancelled", 0), ("pending", 0), ("queued", 0), ("leased", 0)]:
        page = json.loads(await status_tool.coroutine(runtime=runtime, batch_id="batch-query", item_status=status, offset=offset))
        assert page["items"] == []
        assert page["has_more"] is False
        assert page["next_offset"] is None


@pytest.mark.asyncio
async def test_page_cap_and_json_escaping_remain_bounded(batch_query):
    status_tool, runtime, repo = batch_query
    await repo.create_batch(
        batch_id="large",
        user_id="user-1",
        thread_id="thread-1",
        run_id=None,
        tool_call_id="large-call",
        submission_key="large",
        title="Large",
        subagent_type="general-purpose",
        items=[{"key": str(i) + "\\" * 120, "prompt": "Private"} for i in range(21)],
        max_live_items=21,
        max_running_items=1,
        max_attempts=1,
        execution_spec={},
    )
    result = await status_tool.coroutine(runtime=runtime, batch_id="large", item_status="pending", limit=20)
    page = json.loads(result)
    assert len(page["items"]) == 20
    assert page["next_offset"] == 20
    assert len(result) < 12000
    last = json.loads(await status_tool.coroutine(runtime=runtime, batch_id="large", item_status="pending", limit=20, offset=20))
    assert len(last["items"]) == 1
    assert last["has_more"] is False


@pytest.mark.parametrize("parameters", [{"limit": 0}, {"limit": 21}, {"offset": -1}, {"item_status": "accepted"}])
def test_tool_schema_rejects_invalid_query_parameters(parameters):
    from pydantic import ValidationError

    from deerflow.tools.builtins.batch_task_tool import batch_status

    with pytest.raises(ValidationError) as error:
        batch_status.tool_call_schema.model_validate({"batch_id": "batch-query", **parameters})
    assert any(entry["loc"] == (next(iter(parameters)),) for entry in error.value.errors())


@pytest.mark.parametrize("status", [None, "pending", "queued", "leased", "running", "succeeded", "failed", "cancelled"])
def test_model_visible_schema_accepts_valid_query_parameters(status):
    from deerflow.tools.builtins.batch_task_tool import batch_status

    parsed = batch_status.tool_call_schema.model_validate({"batch_id": "batch-query", "item_status": status, "offset": 0, "limit": 20})
    assert parsed.item_status == status
    assert parsed.limit == 20


@pytest.mark.asyncio
async def test_process_global_tool_reads_the_same_owner_scoped_page(batch_query, monkeypatch):
    import importlib

    _status_tool, runtime, repo = batch_query
    service = SubagentBatchService(repository=repo, config=SubagentBatchesConfig(), runtime_config=SubagentRuntimeConfig())
    module = importlib.import_module("deerflow.tools.builtins.batch_task_tool")
    monkeypatch.setattr(module, "get_subagent_batch_submitter", lambda: service)
    result = json.loads(await module.batch_status.coroutine(runtime=runtime, batch_id="batch-query", item_status="failed"))
    assert [item["key"] for item in result["items"]] == ["item-1", "item-3"]
    runtime.context["user_id"] = "user-2"
    assert await module.batch_status.coroutine(runtime=runtime, batch_id="batch-query", item_status="failed") == "Batch not found."
