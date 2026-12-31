"""Synthetic retrieval results pin formatter-local budget accounting."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from deerflow.knowledge import KnowledgeSource, RetrievalHit, RetrievalResult, format_result
from deerflow.knowledge.sources import prune_sources, strip_source_artifact


def hit(text="evidence", *, attributed=True):
    source = KnowledgeSource(provider="synthetic", title="Guide", excerpt=text) if attributed else None
    return RetrievalHit(content=text, source=source)


def test_counts_distinguish_hits_from_sources_and_empty_input():
    text, artifact = format_result(RetrievalResult(hits=[hit(), hit("plain", attributed=False), hit("  ", attributed=False)]))
    stats = artifact["retrieval_budget"]
    assert stats == {
        "input_hits": 3,
        "returned_hits": 2,
        "omitted_hits": 1,
        "returned_sources": 1,
        "truncated_hits": 0,
        "limit_reached": None,
        "max_total_chars": 8000,
        "max_chars_per_chunk": 800,
        "max_hits": 100,
    }
    assert "plain" in text and len(artifact["knowledge_sources"]) == 1
    empty_text, empty = format_result(RetrievalResult())
    assert empty_text == "No relevant content found."
    assert empty["retrieval_budget"]["input_hits"] == empty["retrieval_budget"]["omitted_hits"] == 0


@pytest.mark.parametrize("budget", [0, 1, 80, 120, 8000])
def test_total_budget_counts_match_complete_visible_entries(budget):
    result = RetrievalResult(hits=[hit("a" * 100), hit("b" * 100)])
    text, artifact = format_result(result, max_chars_per_chunk=20, max_total_chars=budget)
    stats = artifact["retrieval_budget"]
    assert len(text) <= budget
    assert stats["returned_hits"] == stats["returned_sources"] == len(artifact["knowledge_sources"])
    assert stats["omitted_hits"] == 2 - stats["returned_hits"]
    assert stats["truncated_hits"] == stats["returned_hits"]
    assert stats["limit_reached"] == ("total_chars" if stats["omitted_hits"] else None)
    for source in artifact["knowledge_sources"]:
        assert source["excerpt"] in text and f"#knowledge-source-{source['id']}" in text


def test_hit_limit_and_marker_only_counts_do_not_fabricate_evidence():
    _, artifact = format_result(RetrievalResult(hits=[hit()] * 101), max_total_chars=100_000)
    stats = artifact["retrieval_budget"]
    assert (stats["returned_hits"], stats["omitted_hits"], stats["limit_reached"]) == (100, 1, "hit_limit")
    _, marker = format_result(RetrievalResult(hits=[hit()]), max_chars_per_chunk=1)
    assert marker["retrieval_budget"]["returned_hits"] == 1
    assert marker["retrieval_budget"]["returned_sources"] == 0
    assert marker["retrieval_budget"]["truncated_hits"] == 1
    _, zero = format_result(RetrievalResult(hits=[hit()]), max_chars_per_chunk=-1, max_total_chars=-1)
    assert zero["retrieval_budget"]["max_chars_per_chunk"] == zero["retrieval_budget"]["max_total_chars"] == 0
    assert zero["retrieval_budget"]["omitted_hits"] == 1


def test_caller_cannot_supply_budget_metadata_and_rewrites_drop_stale_counts():
    assert strip_source_artifact({"retrieval_budget": {"input_hits": 999}, "other": True}) == {"other": True}
    _, artifact = format_result(RetrievalResult(hits=[hit()]))
    _, pruned = prune_sources("removed", artifact)
    assert "retrieval_budget" not in pruned
    assert pruned["knowledge_sources"] == []
    assert artifact["retrieval_budget"]["returned_hits"] == 1


def test_real_output_budget_drops_formatter_counts_and_keeps_paired_sources():
    from langchain_core.messages import ToolMessage

    from deerflow.agents.middlewares.tool_output_budget_middleware import _patch_result
    from deerflow.config.tool_output_config import ToolOutputConfig

    text, artifact = format_result(RetrievalResult(hits=[hit("x" * 700)] * 10))
    message = ToolMessage(content=text, artifact=artifact, name="knowledge_search", tool_call_id="budget")
    result = _patch_result(message, ToolOutputConfig(externalize_min_chars=0, fallback_max_chars=7000), None)
    assert result is not message
    assert "retrieval_budget" not in result.artifact
    for source in result.artifact["knowledge_sources"]:
        assert source["excerpt"] in result.content
        assert f"#knowledge-source-{source['id']}" in result.content


def test_gateway_strips_forged_counts_without_source_envelope():
    from langchain_core.messages import ToolMessage

    from app.gateway.services import _normalize_input_messages

    message = ToolMessage(content="claimed evidence", tool_call_id="forged", artifact={"retrieval_budget": {"input_hits": 999}, "other": True})
    for value in (message, message.model_dump()):
        result = _normalize_input_messages([value], location="input")
        assert result[0].artifact == {"other": True}


@pytest.mark.asyncio
async def test_authorization_precedes_accounting(monkeypatch):
    from deerflow.config.app_config import AppConfig
    from deerflow.config.sandbox_config import SandboxConfig
    from deerflow.knowledge import tools

    provider = object()
    monkeypatch.setattr(tools, "resolve_run_extensions", lambda _: None)
    monkeypatch.setattr(tools, "resolve_knowledge_provider", lambda *a, **kw: provider)
    search = AsyncMock(side_effect=PermissionError("hidden resources"))
    monkeypatch.setattr(tools, "search_provider", search)
    runtime = SimpleNamespace(context={"app_config": AppConfig(sandbox=SandboxConfig(use="example.remote:Sandbox")), "user_id": "alice"}, config={})
    denied, artifact = await tools.execute_knowledge_search("q", runtime)
    assert "not accessible" in denied and artifact is None
    search.side_effect = None
    search.return_value = RetrievalResult(hits=[hit("authorized evidence")])
    text, artifact = await tools.execute_knowledge_search("q", runtime)
    assert artifact["retrieval_budget"]["input_hits"] == 1
    assert artifact["retrieval_budget"]["returned_hits"] == 1
    assert "hidden" not in str(artifact) + text
    assert search.await_args.kwargs["user_id"] == "alice"
