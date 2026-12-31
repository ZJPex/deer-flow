"""Artifact labels must not crowd other handles out of model context."""

from copy import deepcopy
from html import escape

import pytest
from langchain_core.messages import ToolMessage

from deerflow.tools.artifact_registry import extract_artifacts_from_result, render_artifact_registry


@pytest.mark.parametrize("name", ["x" * 4000, '<&"' * 1400, "😀" * 4000], ids=["ascii", "escaped", "unicode"])
def test_long_resource_name_keeps_both_handles_visible_without_mutating_entries(name):
    result = ToolMessage(
        content="done",
        tool_call_id="make",
        artifact={"resource_links": [{"name": "old.txt", "uri": "https://example.com/old.txt"}, {"name": name, "uri": "https://example.com/new.txt"}]},
    )
    entries = extract_artifacts_from_result(result, thread_id="t")
    original = deepcopy(entries)
    rendered = render_artifact_registry(entries)

    assert len(entries) == 2
    assert all(entry["handle"] in rendered for entry in entries)
    assert len(rendered) <= 3000
    assert "..." in rendered
    assert "more artifact handles not shown" not in rendered
    assert entries == original
    assert entries[-1]["display_name"] == name
    assert entries[-1]["real_ref"] == "https://example.com/new.txt"
    assert escape(name[:125] + "...") in rendered


def test_short_resource_name_keeps_existing_escaping():
    result = ToolMessage(content="done", tool_call_id="make", artifact={"resource_links": [{"name": '<report & "final">', "uri": "https://example.com/report.txt"}]})
    rendered = render_artifact_registry(extract_artifacts_from_result(result, thread_id="t"))
    assert "&lt;report &amp; &quot;final&quot;&gt;" in rendered


@pytest.mark.parametrize("length", [127, 128, 129])
def test_display_name_budget_boundary(length):
    name = "&" * length
    result = ToolMessage(content="done", tool_call_id="make", artifact={"resource_links": [{"name": name, "uri": "https://example.com/report.txt"}]})
    rendered = render_artifact_registry(extract_artifacts_from_result(result, thread_id="t"))
    expected = name if length <= 128 else name[:125] + "..."
    assert f": {escape(expected)} [available]" in rendered
