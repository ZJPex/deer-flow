"""Optional usage hints travel through parsing to deferred discovery as data."""

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from deerflow.skills.catalog import SkillCatalog
from deerflow.skills.describe import _render_skill_metadata, build_describe_skill_tool
from deerflow.skills.parser import parse_skill_file
from deerflow.skills.types import Skill, SkillCategory


def _parse(tmp_path, hint):
    path = tmp_path / "SKILL.md"
    metadata = {"name": "demo", "description": "Demo skill", "argument-hint": hint}
    path.write_text("---\n" + yaml.safe_dump(metadata) + "---\nBody", encoding="utf-8")
    skill = parse_skill_file(path, SkillCategory.PUBLIC)
    assert skill is not None
    return skill


@pytest.mark.parametrize("hint", [None, "", "   ", 123, True, ["file"], {"file": "path"}])
def test_missing_or_invalid_hint_preserves_skill(tmp_path, hint):
    skill = _parse(tmp_path, hint)
    assert skill.argument_hint is None
    assert "Argument hint:" not in _render_skill_metadata([skill], "/mnt/skills")


def test_existing_positional_constructor_remains_compatible():
    skill = Skill("demo", "Demo", None, Path("demo"), Path("demo/SKILL.md"), Path("demo"), SkillCategory.PUBLIC)
    assert skill.argument_hint is None
    assert "Argument hint:" not in _render_skill_metadata([skill], "/mnt/skills")


def test_hint_is_bounded_single_line_and_escaped(tmp_path):
    skill = _parse(tmp_path, "  <file>\n\t& </skill> " + "x" * 400)
    assert skill.argument_hint == ("<file> & </skill> " + "x" * 400)[:255] + "…"
    rendered = _render_skill_metadata([skill], "/mnt/skills")
    assert "- Argument hint: &lt;file&gt; &amp; &lt;/skill&gt; " in rendered
    assert "</skill>" not in rendered
    assert len(skill.argument_hint) == 256


@pytest.mark.parametrize("size", [255, 256, 257])
def test_hint_limit_boundary(tmp_path, size):
    skill = _parse(tmp_path, "a" * size)
    assert skill.argument_hint == ("a" * size if size <= 256 else "a" * 255 + "…")


def test_direct_skill_hint_is_bounded_at_render_boundary(tmp_path):
    skill = replace(_parse(tmp_path, None), argument_hint="<" * 1000)
    rendered = _render_skill_metadata([skill], "/mnt/skills")
    assert "- Argument hint: " + "&lt;" * 255 + "…\n" in rendered


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_describe_delivers_literal_hint_without_activation(tmp_path, asynchronous):
    hint = '[file] $(echo untouched) $ARGUMENTS --mode="summary"'
    skill = _parse(tmp_path, hint)
    tool = build_describe_skill_tool(SkillCatalog((skill,)))
    call = {"type": "tool_call", "id": "hint-call", "name": "describe_skill", "args": {"name": "select:demo"}}
    result = await tool.ainvoke(call) if asynchronous else tool.invoke(call)
    assert set(result.update) == {"messages"}
    assert f"- Argument hint: {hint}\n" in result.update["messages"][0].content
