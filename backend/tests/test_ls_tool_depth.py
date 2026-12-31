from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from support.symlinks import symlink_or_skip

from deerflow.sandbox.local.local_sandbox import LocalSandbox
from deerflow.sandbox.tools import ls_tool

_MAX_LS_DEPTH = 5


def _make_local_runtime(tmp_path):
    workspace = tmp_path / "workspace"
    uploads = tmp_path / "uploads"
    outputs = tmp_path / "outputs"
    workspace.mkdir()
    uploads.mkdir()
    outputs.mkdir()
    return SimpleNamespace(
        state={
            "sandbox": {"sandbox_id": "local"},
            "thread_data": {
                "workspace_path": str(workspace),
                "uploads_path": str(uploads),
                "outputs_path": str(outputs),
            },
        },
        context={"thread_id": "thread-1"},
    )


def test_ls_tool_max_depth_is_bounded_in_model_schema() -> None:
    parameters = ls_tool.tool_call_schema.model_json_schema()["properties"]["max_depth"]

    assert parameters["default"] == 2
    assert parameters["minimum"] == 1
    assert parameters["maximum"] == _MAX_LS_DEPTH

    for invalid in (0, _MAX_LS_DEPTH + 1, "2", True):
        with pytest.raises(ValidationError):
            ls_tool.tool_call_schema.model_validate({"path": "/mnt/user-data/workspace", "max_depth": invalid})


@pytest.mark.parametrize(
    ("tool_kwargs", "expected_depth"),
    [({}, 2), ({"max_depth": 1}, 1), ({"max_depth": 2}, 2), ({"max_depth": _MAX_LS_DEPTH}, _MAX_LS_DEPTH)],
)
def test_ls_tool_forwards_default_requested_and_max_depth(monkeypatch, tool_kwargs, expected_depth) -> None:
    class RecordingSandbox:
        def __init__(self) -> None:
            self.calls: list[tuple[str, int]] = []

        def list_dir(self, path: str, max_depth: int = 2) -> list[str]:
            self.calls.append((path, max_depth))
            return [f"{path}/child.txt"]

    sandbox = RecordingSandbox()
    runtime = SimpleNamespace(state={"sandbox": {"sandbox_id": "remote"}}, context={"thread_id": "thread-1"})
    monkeypatch.setattr("deerflow.sandbox.tools.ensure_sandbox_initialized", lambda _: sandbox)
    monkeypatch.setattr("deerflow.sandbox.tools.ensure_thread_directories_exist", lambda _: None)

    result = ls_tool.func(runtime=runtime, path="/mnt/user-data/workspace", description="list", **tool_kwargs)

    assert result.endswith("/child.txt")
    assert sandbox.calls == [("/mnt/user-data/workspace", expected_depth)]


def test_ls_tool_depth_controls_local_listing(tmp_path, monkeypatch) -> None:
    runtime = _make_local_runtime(tmp_path)
    workspace = tmp_path / "workspace"
    current = workspace
    for name in ("level-1", "level-2", "level-3", "level-4"):
        current /= name
        current.mkdir()
    (current / "depth-5.txt").write_text("deep\n", encoding="utf-8")
    monkeypatch.setattr("deerflow.sandbox.tools.ensure_sandbox_initialized", lambda _: LocalSandbox(id="local"))

    depth_one = ls_tool.func(runtime=runtime, path="/mnt/user-data/workspace", max_depth=1)
    default_depth = ls_tool.func(runtime=runtime, path="/mnt/user-data/workspace")
    max_depth = ls_tool.func(runtime=runtime, path="/mnt/user-data/workspace", max_depth=_MAX_LS_DEPTH)

    assert "level-1" in depth_one
    assert "level-2" not in depth_one
    assert "level-2" in default_depth
    assert "level-3" not in default_depth
    assert "depth-5.txt" in max_depth


def test_ls_tool_user_data_root_respects_requested_depth(tmp_path, monkeypatch) -> None:
    runtime = _make_local_runtime(tmp_path)
    (tmp_path / "workspace" / "direct.txt").write_text("visible at depth two\n", encoding="utf-8")
    monkeypatch.setattr("deerflow.sandbox.tools.ensure_sandbox_initialized", lambda _: LocalSandbox(id="local"))

    depth_one = ls_tool.func(runtime=runtime, path="/mnt/user-data", max_depth=1)
    default_depth = ls_tool.func(runtime=runtime, path="/mnt/user-data")

    assert "/mnt/user-data/workspace/" in depth_one
    assert "direct.txt" not in depth_one
    assert "/mnt/user-data/workspace/direct.txt" in default_depth


def test_ls_tool_max_depth_preserves_symlink_boundary(tmp_path, monkeypatch) -> None:
    runtime = _make_local_runtime(tmp_path)
    workspace = tmp_path / "workspace"
    inside = workspace / "inside"
    outside = tmp_path / "outside"
    inside.mkdir()
    outside.mkdir()
    (outside / "secret.txt").write_text("do not expose\n", encoding="utf-8")
    symlink_or_skip(inside / "outside-link", outside)
    monkeypatch.setattr("deerflow.sandbox.tools.ensure_sandbox_initialized", lambda _: LocalSandbox(id="local"))

    result = ls_tool.func(runtime=runtime, path="/mnt/user-data/workspace", max_depth=_MAX_LS_DEPTH)

    assert "secret.txt" not in result
    assert "outside-link" not in result
    assert str(outside) not in result


def test_ls_tool_max_depth_preserves_character_budget(monkeypatch) -> None:
    class ManyEntriesSandbox:
        def list_dir(self, path: str, max_depth: int = 2) -> list[str]:
            assert max_depth == _MAX_LS_DEPTH
            return [f"{path}/nested/file-{index:03d}.txt" for index in range(100)]

    runtime = SimpleNamespace(state={"sandbox": {"sandbox_id": "remote"}}, context={"thread_id": "thread-1"})
    monkeypatch.setattr("deerflow.sandbox.tools.ensure_sandbox_initialized", lambda _: ManyEntriesSandbox())
    monkeypatch.setattr("deerflow.sandbox.tools.ensure_thread_directories_exist", lambda _: None)
    monkeypatch.setattr(
        "deerflow.config.app_config.get_app_config",
        lambda: SimpleNamespace(sandbox=SimpleNamespace(ls_output_max_chars=180)),
    )

    result = ls_tool.func(runtime=runtime, path="/mnt/user-data/workspace", max_depth=_MAX_LS_DEPTH)

    assert len(result) <= 180
    assert "[truncated:" in result
