"""Batch ``str_replace`` validates one file snapshot before publishing once."""

from unittest.mock import MagicMock

import pytest

from deerflow.sandbox.exceptions import SandboxError
from deerflow.sandbox.tools import str_replace_tool

PATH = "/mnt/user-data/outputs/example.txt"


def _invoke_batch(
    monkeypatch,
    content: str,
    edits: list[dict[str, object]],
    *,
    write_error: SandboxError | None = None,
    **legacy_args,
):
    sandbox = MagicMock()
    sandbox.id = "remote:e09"
    sandbox.read_file.return_value = content
    sandbox.write_file.side_effect = write_error
    monkeypatch.setattr("deerflow.sandbox.tools.ensure_sandbox_initialized", lambda runtime: sandbox)
    monkeypatch.setattr("deerflow.sandbox.tools.ensure_thread_directories_exist", lambda runtime: None)
    monkeypatch.setattr("deerflow.sandbox.tools.is_local_sandbox", lambda runtime: False)

    result = str_replace_tool.func(
        runtime=MagicMock(),
        path=PATH,
        description="apply related edits",
        edits=edits,
        **legacy_args,
    )
    return result, sandbox


def test_batch_edits_publish_once_after_full_preflight(monkeypatch) -> None:
    result, sandbox = _invoke_batch(
        monkeypatch,
        "alpha\nbeta\ngamma\n",
        [
            {"old_str": "alpha", "new_str": "ALPHA"},
            {"old_str": "gamma", "new_str": "GAMMA"},
        ],
    )

    assert result == "OK"
    sandbox.read_file.assert_called_once_with(PATH)
    sandbox.write_file.assert_called_once_with(PATH, "ALPHA\nbeta\nGAMMA\n")


def test_batch_missing_later_edit_does_not_publish_partial_result(monkeypatch) -> None:
    result, sandbox = _invoke_batch(
        monkeypatch,
        "alpha\nbeta\n",
        [
            {"old_str": "alpha", "new_str": "ALPHA"},
            {"old_str": "missing", "new_str": "MISSING"},
        ],
    )

    assert result.startswith("Error: Edit 2 string to replace not found")
    sandbox.write_file.assert_not_called()


@pytest.mark.parametrize(
    "edits",
    [
        [
            {"old_str": "abc", "new_str": "X"},
            {"old_str": "cde", "new_str": "Y"},
        ],
        [
            {"old_str": "abc", "new_str": "X"},
            {"old_str": "abc", "new_str": "Y"},
        ],
    ],
    ids=["partial-overlap", "same-range"],
)
def test_batch_overlapping_source_ranges_are_rejected_without_write(monkeypatch, edits) -> None:
    result, sandbox = _invoke_batch(monkeypatch, "abcdef", edits)

    assert result.startswith("Error: Edits 1 and 2 overlap")
    sandbox.write_file.assert_not_called()


def test_batch_adjacent_source_ranges_are_allowed(monkeypatch) -> None:
    result, sandbox = _invoke_batch(
        monkeypatch,
        "abcdef",
        [
            {"old_str": "abc", "new_str": "X"},
            {"old_str": "def", "new_str": "Y"},
        ],
    )

    assert result == "OK"
    sandbox.write_file.assert_called_once_with(PATH, "XY")


def test_batch_edits_match_the_same_prewrite_snapshot(monkeypatch) -> None:
    result, sandbox = _invoke_batch(
        monkeypatch,
        "alpha beta",
        [
            {"old_str": "alpha", "new_str": "beta"},
            {"old_str": "beta", "new_str": "gamma"},
        ],
    )

    assert result == "OK"
    sandbox.write_file.assert_called_once_with(PATH, "beta gamma")


def test_batch_replace_all_uses_non_overlapping_snapshot_matches(monkeypatch) -> None:
    result, sandbox = _invoke_batch(
        monkeypatch,
        "a a b",
        [
            {"old_str": "a", "new_str": "A", "replace_all": True},
            {"old_str": "b", "new_str": "B"},
        ],
    )

    assert result == "OK"
    sandbox.write_file.assert_called_once_with(PATH, "A A B")


def test_batch_replace_all_overlap_is_rejected_without_write(monkeypatch) -> None:
    result, sandbox = _invoke_batch(
        monkeypatch,
        "a a",
        [
            {"old_str": "a", "new_str": "A", "replace_all": True},
            {"old_str": "a a", "new_str": "whole"},
        ],
    )

    assert result.startswith("Error: Edits 1 and 2 overlap")
    sandbox.write_file.assert_not_called()


def test_batch_provider_write_failure_is_not_retried(monkeypatch) -> None:
    result, sandbox = _invoke_batch(
        monkeypatch,
        "alpha",
        [{"old_str": "alpha", "new_str": "ALPHA"}],
        write_error=SandboxError("provider write interrupted"),
    )

    assert result == "Error: provider write interrupted"
    sandbox.write_file.assert_called_once_with(PATH, "ALPHA")


def test_batch_non_replace_all_requires_a_unique_match(monkeypatch) -> None:
    result, sandbox = _invoke_batch(monkeypatch, "alpha alpha", [{"old_str": "alpha", "new_str": "ALPHA"}])

    assert "Edit 1" in result
    assert "found 2 matches" in result
    sandbox.write_file.assert_not_called()


def test_batch_matches_each_edit_to_native_line_endings(monkeypatch) -> None:
    result, sandbox = _invoke_batch(
        monkeypatch,
        "first\r\nsecond\r\nthird\r\n",
        [
            {"old_str": "first\nsecond", "new_str": "one\ntwo"},
            {"old_str": "third", "new_str": "THIRD"},
        ],
    )

    assert result == "OK"
    sandbox.write_file.assert_called_once_with(PATH, "one\r\ntwo\r\nTHIRD\r\n")


def test_empty_batch_is_rejected_without_write(monkeypatch) -> None:
    result, sandbox = _invoke_batch(monkeypatch, "alpha", [])

    assert result == "Error: edits must be a non-empty array."
    sandbox.write_file.assert_not_called()


def test_batch_and_legacy_arguments_are_mutually_exclusive(monkeypatch) -> None:
    result, sandbox = _invoke_batch(
        monkeypatch,
        "alpha",
        [{"old_str": "alpha", "new_str": "ALPHA"}],
        old_str="alpha",
        new_str="ALPHA",
    )

    assert result == "Error: provide either edits or old_str/new_str, not both."
    sandbox.write_file.assert_not_called()


def test_batch_empty_old_strings_are_noops_without_a_provider_write(monkeypatch) -> None:
    result, sandbox = _invoke_batch(monkeypatch, "alpha", [{"old_str": "", "new_str": "prefix"}])

    assert result == "OK"
    sandbox.read_file.assert_called_once_with(PATH)
    sandbox.write_file.assert_not_called()
