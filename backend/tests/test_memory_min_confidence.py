"""Acceptance contract for opt-in confidence filtering before retrieval limits."""

import json
from types import SimpleNamespace

import pytest

from deerflow.agents.memory.backends.deermem.deer_mem import DeerMem
from deerflow.agents.memory.backends.deermem.deermem.core.retrieval import FTS5RetrievalAdapter
from deerflow.agents.memory.tools import memory_search_tool


@pytest.mark.parametrize("strategy", ["fts5", "substring", "relevance", "broken"])
def test_filter_before_limit_and_preserve_scope(tmp_path, monkeypatch, strategy):
    monkeypatch.setenv("DEER_FLOW_HOME", str(tmp_path))
    config = {"storage_path": str(tmp_path), "token_counting": "char", "retrieval_relevance_enabled": strategy == "relevance"}
    if strategy == "substring":
        config["retrieval_adapter"] = ""
    manager = DeerMem(backend_config=config)
    try:
        for i in range(12):
            manager.create_fact(f"python {i}", confidence=0.2, user_id="alice", agent_name="a")
        _, wanted = manager.create_fact("python trusted", confidence=0.8, user_id="alice", agent_name="a")
        manager.create_fact("python other category", category="preference", confidence=1, user_id="alice", agent_name="a")
        manager.create_fact("python other agent", confidence=1, user_id="alice", agent_name="b")
        manager.create_fact("python other user", confidence=1, user_id="bob", agent_name="a")
        if strategy == "broken":
            monkeypatch.setattr(manager._storage, "search_facts", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("offline")))
        results = manager.search("python", top_k=1, category="context", min_confidence=0.8, user_id="alice", agent_name="a")
        assert [fact["id"] for fact in results] == [wanted]
        assert manager.search("python", min_confidence=1, category="context", user_id="alice", agent_name="a") == []
        assert manager.search("python", min_confidence=None, user_id="alice", agent_name="a") == manager.search("python", user_id="alice", agent_name="a")
    finally:
        manager.close()


def test_fts_filter_precedes_candidate_window(tmp_path):
    adapter = FTS5RetrievalAdapter(tmp_path / "index.sqlite3")
    scope = {"userId": "alice", "agentName": "a"}
    try:
        for i in range(30):
            adapter.upsert({"id": str(i), "content": "python", "confidence": 0.1}, scope=scope, path="")
        adapter.upsert({"id": "trusted", "content": "python " + "extra " * 100, "confidence": 0.8}, scope=scope, path="")
        results = adapter.search("python", scopes=[scope], top_k=1, mode="fts5", filters={"min_confidence": 0.8})
        assert [row["fact"]["id"] for row in results] == ["trusted"]
    finally:
        adapter.close()


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan"), float("inf")])
def test_tool_rejects_invalid_threshold_before_backend(monkeypatch, threshold):
    monkeypatch.setattr("deerflow.agents.memory.tools.get_memory_manager", lambda: pytest.fail("backend must not load"))
    result = json.loads(memory_search_tool.func(runtime=None, query="python", min_confidence=threshold))
    assert "min_confidence" in result["error"]


def test_legacy_backend_omission_and_explicit_rejection(monkeypatch):
    calls = []

    def search(query, top_k, *, user_id, agent_name, category):
        calls.append((query, top_k, user_id, agent_name, category))
        return []

    monkeypatch.setattr("deerflow.agents.memory.tools.get_memory_manager", lambda: SimpleNamespace(search=search))
    assert json.loads(memory_search_tool.func(runtime=None, query="python")) == {"results": [], "count": 0}
    result = json.loads(memory_search_tool.func(runtime=None, query="python", min_confidence=0))
    assert "does not support min_confidence" in result["error"]
    assert len(calls) == 1


def test_tool_forwards_threshold_and_scope(monkeypatch):
    calls = []
    manager = SimpleNamespace(supports_min_confidence=True, search=lambda *a, **kw: calls.append(kw) or [])
    monkeypatch.setattr("deerflow.agents.memory.tools.get_memory_manager", lambda: manager)
    monkeypatch.setattr("deerflow.agents.memory.tools.resolve_runtime_user_id", lambda runtime: "alice")
    runtime = SimpleNamespace(context={"agent_name": "a"})
    assert json.loads(memory_search_tool.func(runtime=runtime, query="python", category="context", limit=2, min_confidence=0.8))["count"] == 0
    assert calls == [{"top_k": 2, "user_id": "alice", "agent_name": "a", "category": "context", "min_confidence": 0.8}]


def test_custom_retrieval_without_capability_is_rejected(tmp_path):
    manager = DeerMem(backend_config={"storage_path": str(tmp_path), "token_counting": "char"})
    original = manager._storage._retrieval
    manager._storage._retrieval = SimpleNamespace(search=lambda **kw: pytest.fail("unsupported adapter must not run"))
    try:
        with pytest.raises(NotImplementedError, match="min_confidence"):
            manager.search("python", min_confidence=0.8)
    finally:
        manager._storage._retrieval = original
        manager.close()


@pytest.mark.parametrize("backend", ["noop", "mem0", "honcho", "openviking"])
def test_remote_backends_reject_before_access(backend):
    import importlib

    module = importlib.import_module(f"deerflow.agents.memory.backends.{backend}")
    with pytest.raises(NotImplementedError, match="does not support min_confidence"):
        module.MANAGER_CLASS.search(SimpleNamespace(), "python", min_confidence=0.8, user_id="alice", agent_name="a")


def test_tool_schema_exposes_optional_threshold():
    schema = memory_search_tool.tool_call_schema.model_json_schema()
    assert "min_confidence" in schema["properties"]
    assert "min_confidence" not in schema.get("required", [])


@pytest.mark.parametrize("threshold", [0.0, 1.0])
def test_inclusive_boundary(tmp_path, threshold):
    manager = DeerMem(backend_config={"storage_path": str(tmp_path), "token_counting": "char"})
    try:
        _, fact_id = manager.create_fact("python boundary", confidence=threshold, user_id="alice")
        assert [f["id"] for f in manager.search("python", min_confidence=threshold, user_id="alice")] == [fact_id]
    finally:
        manager.close()
