"""Indented code must not consume PDF-style outline heading slots."""

from pathlib import Path

import pytest

from deerflow.utils.file_outline import MAX_OUTLINE_ENTRIES, extract_outline


@pytest.mark.parametrize("indent", ["    ", "     ", "\t", " \t", "  \t", "   \t"])
@pytest.mark.parametrize("heading", ["**ITEM 1. FAKE**", "**1** **Fake heading**"])
def test_indented_bold_code_does_not_hide_real_headings(tmp_path: Path, indent: str, heading: str) -> None:
    document = tmp_path / "guide.md"
    document.write_text((indent + heading + "\n") * (MAX_OUTLINE_ENTRIES + 1) + "**PART II**\n**2** **Results**\n", encoding="utf-8")

    assert extract_outline(document) == [
        {"title": "PART II", "line": MAX_OUTLINE_ENTRIES + 2},
        {"title": "2 Results", "line": MAX_OUTLINE_ENTRIES + 3},
    ]


@pytest.mark.parametrize("indent", ["", " ", "  ", "   "])
@pytest.mark.parametrize(("heading", "title"), [("**ITEM 1. BUSINESS**", "ITEM 1. BUSINESS"), ("**1** **Introduction**", "1 Introduction")])
def test_bold_headings_allow_up_to_three_spaces(tmp_path: Path, indent: str, heading: str, title: str) -> None:
    document = tmp_path / "guide.md"
    document.write_text("Intro\n\n" + indent + heading + " \t\n", encoding="utf-8")

    assert extract_outline(document) == [{"title": title, "line": 3}]
