"""Tests for the generic skill delivery with stub hooks.

Covers: an ``unavailable`` reason skips without calling the loader; the
cached result; the record shape (``skill_record``, provenance between
``status`` and ``chars``); the command block (topic words name sections, the
word ``dot`` names graphviz, a filtered-out section is never sent, the default
filter sends no section); and ``command_skill_delivery``/``skill_briefs``
records including an empty ``tool_skills``.
"""

from __future__ import annotations

from typing import Any

import pytest

from skillcap.delivery import (
    MODE_COMMAND,
    MODE_PROMPT,
    SkillDelivery,
    command_skill_block,
    skill_record,
    with_skill_briefs,
)
from skillcap.format import ParsedSkill

_SKILL = "test-skill"
_LANGUAGES = {"mermaid": "mermaid", "graphviz": "graphviz", "dot": "graphviz"}


def _sections() -> dict[str, str]:
    return {"mermaid": "m", "graphviz": "g", "Notes": "n"}


def _parsed(name: str = _SKILL, brief: str = "b") -> ParsedSkill:
    return ParsedSkill(name=name, description="d", brief=brief, sections=_sections())


def _language_of(word: str) -> str | None:
    return _LANGUAGES.get(word)


def _delivery(
    skill: ParsedSkill | None,
    *,
    unavailable: Any = lambda: None,
    tool_skills: dict[str, str] | None = None,
    provenance: Any = lambda skill: {},
    section_filter: Any = _language_of,
) -> tuple[SkillDelivery[ParsedSkill], list[Any]]:
    calls: list[Any] = []

    def load(context: Any, name: str) -> ParsedSkill | None:
        calls.append(name)
        return skill

    return (
        SkillDelivery(
            tool_skills=({"render": _SKILL} if tool_skills is None else tool_skills),
            load_skill=load,
            unavailable=unavailable,
            section_filter=section_filter,
            provenance=provenance,
        ),
        calls,
    )


class TestResolve:
    def test_an_unavailable_reason_skips_without_calling_the_loader(self) -> None:
        delivery, calls = _delivery(_parsed(), unavailable=lambda: "off")
        assert delivery.resolve(object(), _SKILL, {}) == (None, "off")
        assert calls == []

    def test_the_result_is_cached_so_the_loader_runs_once(self) -> None:
        delivery, calls = _delivery(_parsed())
        cache: dict[str, tuple[ParsedSkill | None, str]] = {}
        skill, _ = delivery.resolve(object(), _SKILL, cache)
        delivery.resolve(object(), _SKILL, cache)
        assert skill is not None and skill.name == _SKILL
        assert calls == [_SKILL]

    @pytest.mark.parametrize(
        "skill, reason",
        [
            (None, "not found, not visible, or not a valid skill note"),
            (
                _parsed(name="other"),
                "the note declares the name 'other'",
            ),
            (_parsed(brief=""), "the skill has no ## Brief"),
        ],
    )
    def test_a_skill_that_cannot_be_used_keeps_the_reason(
        self, skill: ParsedSkill | None, reason: str
    ) -> None:
        delivery, _ = _delivery(skill)
        assert delivery.resolve(object(), _SKILL, {}) == (None, reason)


class TestHelpers:
    def test_skill_record_key_order(self) -> None:
        assert skill_record("A", _SKILL, "skipped", reason="r") == {
            "agent": "A",
            "skill": _SKILL,
            "mode": MODE_PROMPT,
            "status": "skipped",
            "reason": "r",
        }
        assert skill_record("A", _SKILL, "x", mode=MODE_COMMAND)["mode"] == "command"

    def test_each_skill_is_resolved_once_per_run(self) -> None:
        delivery, calls = _delivery(_parsed())
        records: list[dict[str, Any]] = []
        cache: dict[str, tuple[ParsedSkill | None, str]] = {}
        delivery.skill_briefs(object(), "A", ["render"], records, cache)
        delivery.skill_briefs(object(), "B", ["render"], records, cache)
        assert calls == [_SKILL]
        assert [r["agent"] for r in records] == ["A", "B"]

    def test_briefs_follow_the_given_prompt_in_order(self) -> None:
        text = with_skill_briefs(
            "base\n\ncatalog",
            [_parsed(), _parsed(name="second", brief="B2")],
        )
        assert text == (
            f"base\n\ncatalog\n\n[Skill: {_SKILL}]\nb\n\n[Skill: second]\nB2"
        )


class TestCommandSkillBlock:
    def _block(self, skill: ParsedSkill, topic: str) -> str:
        return command_skill_block(skill, topic, _language_of)

    def test_a_topic_naming_one_language_sends_only_that_section(self) -> None:
        block = self._block(_parsed(), "draw the mermaid flow")
        assert "b" in block
        assert "## mermaid\nm" in block
        assert "## graphviz" not in block

    def test_the_word_dot_names_the_graphviz_section(self) -> None:
        block = self._block(_parsed(), "make it a dot chart")
        assert "## graphviz\ng" in block
        assert "## mermaid" not in block

    def test_two_named_languages_keep_both_in_note_order(self) -> None:
        block = self._block(_parsed(), "compare mermaid and graphviz")
        assert block.index("## mermaid") < block.index("## graphviz")

    def test_a_topic_naming_no_language_sends_every_language_section(self) -> None:
        block = self._block(_parsed(), "draw the architecture")
        assert "## mermaid\nm" in block
        assert "## graphviz\ng" in block

    def test_a_filtered_out_section_is_never_sent(self) -> None:
        for topic in ("mermaid", "draw it", "", "notes"):
            assert "## Notes" not in self._block(_parsed(), topic)

    def test_the_default_section_filter_sends_no_section(self) -> None:
        block = command_skill_block(_parsed(), "mermaid")
        assert block == f"[Skill: {_SKILL}]\n\nb\n\nRequest: mermaid"

    def test_the_block_ends_with_the_sanitized_request(self) -> None:
        assert self._block(_parsed(), "a mermaid").endswith("Request: a mermaid")

    def test_quotes_brackets_and_newlines_are_removed_from_the_request(self) -> None:
        block = command_skill_block(_parsed(), 'use [mermaid]\n"now"\nfast')
        assert block.split("\n\n")[-1] == "Request: use mermaid now fast"

    def test_an_empty_topic_sends_no_request_line(self) -> None:
        assert "Request:" not in command_skill_block(_parsed(), "")

    def test_the_first_line_is_the_skill_marker(self) -> None:
        assert command_skill_block(_parsed(), "mermaid").splitlines()[0] == (
            f"[Skill: {_SKILL}]"
        )


class TestCommandSkillDelivery:
    def test_a_loaded_skill_returns_the_block_and_one_injected_record(self) -> None:
        skill = _parsed()
        delivery, _ = _delivery(
            skill, provenance=lambda s: {"id": "note-1", "sha256": "abc"}
        )
        records: list[dict[str, Any]] = []
        block = delivery.command_skill_delivery(
            object(), _SKILL, "A", "a mermaid", records, {}
        )
        assert block == command_skill_block(skill, "a mermaid", _language_of)
        assert records == [
            {
                "agent": "A",
                "skill": _SKILL,
                "mode": "command",
                "status": "injected",
                "id": "note-1",
                "sha256": "abc",
                "chars": len(block),
            }
        ]

    def test_an_unavailable_skill_returns_empty_and_one_skipped_record(self) -> None:
        delivery, _ = _delivery(_parsed(), unavailable=lambda: "off")
        records: list[dict[str, Any]] = []
        assert (
            delivery.command_skill_delivery(object(), _SKILL, "A", "t", records, {})
            == ""
        )
        assert records == [
            {
                "agent": "A",
                "skill": _SKILL,
                "mode": "command",
                "status": "skipped",
                "reason": "off",
            }
        ]


class TestSkillBriefs:
    def test_empty_tool_skills_returns_no_brief_and_records_nothing(self) -> None:
        delivery, calls = _delivery(_parsed(), tool_skills={})
        records: list[dict[str, Any]] = []
        assert delivery.skill_briefs(object(), "A", ["render"], records, {}) == []
        assert records == []
        assert calls == []

    def test_provenance_keys_sit_between_status_and_chars(self) -> None:
        delivery, _ = _delivery(
            _parsed(), provenance=lambda s: {"id": "note-1", "source": "ws"}
        )
        records: list[dict[str, Any]] = []
        delivery.skill_briefs(object(), "A", ["render"], records, {})
        assert list(records[0]) == [
            "agent",
            "skill",
            "mode",
            "status",
            "id",
            "source",
            "chars",
        ]

    def test_prompt_delivery_records_mode_prompt(self) -> None:
        delivery, _ = _delivery(_parsed())
        records: list[dict[str, Any]] = []
        delivery.skill_briefs(object(), "A", ["render"], records, {})
        assert [r["mode"] for r in records] == ["prompt"]

    def test_an_unavailable_reason_skips_without_calling_the_loader(self) -> None:
        delivery, calls = _delivery(_parsed(), unavailable=lambda: "off")
        records: list[dict[str, Any]] = []
        assert delivery.skill_briefs(object(), "A", ["render"], records, {}) == []
        assert calls == []
        assert records[0]["status"] == "skipped"
        assert records[0]["reason"] == "off"
