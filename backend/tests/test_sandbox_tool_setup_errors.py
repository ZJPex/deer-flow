from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from deerflow.sandbox import tools


@pytest.mark.parametrize(
    "tool_name,kwargs",
    [
        ("ls_tool", {}),
        ("glob_tool", {"pattern": "*"}),
        ("grep_tool", {"pattern": "needle"}),
        ("str_replace_tool", {"old_str": "old", "new_str": "new"}),
    ],
)
@pytest.mark.parametrize("stage", ["ensure_sandbox_initialized", "ensure_thread_directories_exist"])
@pytest.mark.parametrize("error_type", [FileNotFoundError, PermissionError])
def test_setup_failure_returns_tool_error(monkeypatch, tool_name, kwargs, stage, error_type):
    runtime = SimpleNamespace(state={}, context={})
    sandbox = Mock()
    monkeypatch.setattr(tools, "resolve_runtime_user_id", lambda runtime: None)
    monkeypatch.setattr(tools, "_is_disabled_skill_path", lambda *args, **kwargs: False)
    monkeypatch.setattr(tools, "ensure_sandbox_initialized", lambda runtime: sandbox)
    monkeypatch.setattr(tools, "ensure_thread_directories_exist", lambda runtime: None)
    monkeypatch.setattr(tools, stage, Mock(side_effect=error_type("setup failed")))
    path = "/mnt/user-data/workspace/example.txt"

    result = getattr(tools, tool_name).func(runtime=runtime, path=path, **kwargs)

    assert result.startswith("Error: ")
    assert path in result
    assert ("not found" if error_type is FileNotFoundError else "Permission denied") in result
    assert sandbox.mock_calls == []
