"""Acceptance criteria admission feedback contracts."""

import pytest

from deerflow.subagents.report_contract import normalize_acceptance_criteria, normalize_acceptance_criteria_with_feedback


def test_limits_report_original_positions():
    criteria, feedback = normalize_acceptance_criteria_with_feedback(["x" * 501] + ["ok"] * 20)
    assert criteria == ["x" * 500] + ["ok"] * 19
    assert feedback == {"accepted_count": 20, "omitted_count": 1, "truncated_indices": [1]}
    assert normalize_acceptance_criteria(criteria) == criteria
    assert normalize_acceptance_criteria_with_feedback(criteria)[1] == {"accepted_count": 20, "omitted_count": 0, "truncated_indices": []}


def test_empty_and_invalid_entries_count_as_omitted():
    criteria, feedback = normalize_acceptance_criteria_with_feedback(["", None, "ok"])
    assert criteria == ["ok"]
    assert feedback == {"accepted_count": 1, "omitted_count": 2, "truncated_indices": []}


def test_no_criteria():
    assert normalize_acceptance_criteria_with_feedback(None) == ([], {"accepted_count": 0, "omitted_count": 0, "truncated_indices": []})


def test_feedback_reaches_child_prompt_without_echoing_omitted_text():
    from deerflow.subagents.report_contract import render_acceptance_criteria_block

    block = render_acceptance_criteria_block(["ok"] * 20 + ["omitted secret"])
    assert "accepted=20, omitted=1" in block
    assert "omitted secret" not in block


def test_original_indices_include_omitted_blank_entries():
    criteria, feedback = normalize_acceptance_criteria_with_feedback([" ", "x" * 501])
    assert len(criteria[0]) == 500
    assert feedback["truncated_indices"] == [2]
    assert feedback["omitted_count"] == 1


def test_sanitizer_expansion_counts_as_truncation_and_stays_idempotent():
    criteria, feedback = normalize_acceptance_criteria_with_feedback(["x" * 495 + "<system>"])
    assert feedback["truncated_indices"] == [1]
    assert "<system" not in criteria[0]
    assert normalize_acceptance_criteria(criteria) == criteria


def test_completed_tool_message_discloses_admission_without_rewriting_report():
    from deerflow.tools.builtins.task_tool import _task_result_command

    message = _task_result_command(tool_call_id="c1", status="completed", result="original report", acceptance_criteria=["x" * 501] + ["ok"] * 20).update["messages"][0]
    assert "accepted=20, omitted=1" in message.content
    assert "indices (1-based)=[1]" in message.content
    assert "original report" in message.content


def test_unchanged_criteria_do_not_add_feedback():
    from deerflow.subagents.report_contract import render_acceptance_criteria_feedback

    assert render_acceptance_criteria_feedback(["ok"]) == ""


@pytest.mark.asyncio
async def test_task_completion_passes_original_criteria_to_feedback(monkeypatch, tmp_path):
    import importlib
    from enum import Enum
    from types import SimpleNamespace

    from deerflow.subagents.config import SubagentConfig

    module = importlib.import_module("deerflow.tools.builtins.task_tool")

    class Status(Enum):
        COMPLETED = "completed"

    class Executor:
        def __init__(self, **kwargs):
            assert kwargs["acceptance_criteria"] == ["x" * 501] + ["ok"] * 20

        def execute_async(self, prompt, task_id=None):
            return task_id

    async def no_sleep(_):
        pass

    monkeypatch.setattr(module, "SubagentStatus", Status)
    monkeypatch.setattr(module, "SubagentExecutor", Executor)
    monkeypatch.setattr(module, "get_subagent_config", lambda _: SubagentConfig(name="general-purpose", description="helper", system_prompt="base", max_turns=50, timeout_seconds=10))
    monkeypatch.setattr(module, "get_available_subagent_names", lambda **kwargs: ["general-purpose"])
    monkeypatch.setattr(module, "get_stream_writer", lambda: lambda _: None)
    monkeypatch.setattr(module.asyncio, "sleep", no_sleep)
    monkeypatch.setattr("deerflow.tools.get_available_tools", lambda **kwargs: [])
    result = SimpleNamespace(status=Status.COMPLETED, ai_messages=[], result="done", error=None, stop_reason=None, token_usage_records=[], usage_reported=False, tool_receipts=None, bash_executions=None)
    monkeypatch.setattr(module, "get_background_task_result", lambda _: result)
    runtime = SimpleNamespace(state={"thread_data": {"workspace_path": str(tmp_path), "uploads_path": str(tmp_path), "outputs_path": str(tmp_path)}}, context={"thread_id": "thread-1"}, config={"metadata": {"model_name": "test-model"}})
    command = await module.task_tool.coroutine(runtime=runtime, prompt="p", subagent_type="general-purpose", tool_call_id="tc-feedback", acceptance_criteria=["x" * 501] + ["ok"] * 20)
    assert "accepted=20, omitted=1" in command.update["messages"][0].content
    assert "indices (1-based)=[1]" in command.update["messages"][0].content
