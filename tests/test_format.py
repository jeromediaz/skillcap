"""Pure tests of the skill note format: the standard and pinceau6 dialects,
parsing, caps, ``run_on`` and lint."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from skillcap.format import (
    BRIEF_MAX_CHARS,
    COMPATIBILITY_MAX_CHARS,
    DESCRIPTION_MAX_CHARS,
    NAME_MAX_CHARS,
    SECTION_MAX_CHARS,
    STANDARD_SKILL_RULES,
    SkillRules,
    parse_run_on,
    parse_skill_body,
    text_issues,
)

_BODY = """---
name: agent-diagrams
description: How to write diagrams that compile
---
## Brief
Use render_diagram first.

## mermaid
Quote labels with brackets.

```text
## not a heading
```

## d2
Use `->` for edges.
"""

#: The pinceau6 dialect: brief required, caps and wikilinks enforced, its own
#: ``input`` kinds and ``run_on`` surfaces.
_P6 = SkillRules(
    spec_names=False,
    require_brief=True,
    caps=True,
    wikilinks=True,
    input_kinds=("image", "text"),
    run_on_surfaces=("capture",),
)
_RUN_ON_SURFACES = ("capture",)


class TestParseSkillBody:
    def test_reads_name_description_brief_and_sections(self) -> None:
        skill = parse_skill_body(_BODY)
        assert skill is not None
        assert (skill.name, skill.description) == (
            "agent-diagrams",
            "How to write diagrams that compile",
        )
        assert skill.brief == "Use render_diagram first."
        assert set(skill.sections) == {"mermaid", "d2"}
        assert "## not a heading" in skill.sections["mermaid"]

    def test_a_body_without_a_name_is_not_a_skill(self) -> None:
        assert parse_skill_body("---\ndescription: x\n---\n## Brief\nhi") is None
        assert parse_skill_body("## Brief\nno front matter") is None

    def test_brief_and_sections_are_capped_and_the_cut_is_logged(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        body = (
            "---\nname: big\n---\n## Brief\n"
            + "b" * (BRIEF_MAX_CHARS + 50)
            + "\n## long\n"
            + "s" * (SECTION_MAX_CHARS + 50)
        )
        with caplog.at_level(logging.WARNING):
            skill = parse_skill_body(body, rules=_P6)
        assert skill is not None
        assert len(skill.brief) == BRIEF_MAX_CHARS
        assert len(skill.sections["long"]) == SECTION_MAX_CHARS
        assert caplog.text.count("truncated") == 2

    def test_input_text_parses_to_text_input_kind(self) -> None:
        skill = parse_skill_body("---\nname: s\ninput: text\n---\n## Brief\nDo it.\n")
        assert skill is not None
        assert skill.input_kind == "text"

    def test_missing_input_defaults_to_image(self) -> None:
        skill = parse_skill_body("---\nname: s\n---\n## Brief\nDo it.\n")
        assert skill is not None
        assert skill.input_kind == "image"

    def test_unknown_input_defaults_to_image_without_raising(self) -> None:
        skill = parse_skill_body(
            "---\nname: s\ninput: nonsense\n---\n## Brief\nDo it.\n"
        )
        assert skill is not None
        assert skill.input_kind == "image"


class TestFrontmatterEntries:
    """Frontmatter entries (``key``/``value`` pairs) overlay a YAML block."""

    def test_entries_supply_name_and_description(self) -> None:
        entries = [
            SimpleNamespace(key="name", value="from-entries"),
            SimpleNamespace(key="description", value="entry description"),
        ]
        skill = parse_skill_body("## Brief\nhi\n\n## d2\nuse ->", entries)
        assert skill is not None
        assert (skill.name, skill.description) == ("from-entries", "entry description")
        assert skill.brief == "hi"
        assert set(skill.sections) == {"d2"}

    def test_entries_win_over_a_yaml_block_in_the_body(self) -> None:
        skill = parse_skill_body(_BODY, [SimpleNamespace(key="name", value="renamed")])
        assert skill is not None
        assert skill.name == "renamed"
        assert skill.description == "How to write diagrams that compile"

    def test_an_input_entry_sets_the_input_kind(self) -> None:
        def kind(value: str) -> str:
            skill = parse_skill_body(
                "## Brief\nhi",
                [
                    SimpleNamespace(key="name", value="s"),
                    SimpleNamespace(key="input", value=value),
                ],
            )
            assert skill is not None
            return skill.input_kind

        assert kind("text") == "text"
        assert kind("Text") == "text"
        assert kind("nonsense") == "image"

    def test_an_input_key_in_the_body_block_joins_the_name_entries(self) -> None:
        skill = parse_skill_body(
            "---\ninput: text\n---\n## Brief\nhi",
            [SimpleNamespace(key="name", value="s")],
        )
        assert skill is not None
        assert (skill.name, skill.input_kind, skill.brief) == ("s", "text", "hi")


def _skill_body(name: str, run_on_line: str = "") -> str:
    return f"---\nname: {name}\ndescription: d\n{run_on_line}---\n## Brief\nDo it.\n"


def test_run_on_capture_in_frontmatter_entries_parses_to_capture_tuple() -> None:
    skill = parse_skill_body(
        "## Brief\nhi",
        [
            SimpleNamespace(key="name", value="s"),
            SimpleNamespace(key="run_on", value="capture"),
        ],
        rules=_P6,
    )
    assert skill is not None
    assert skill.run_on == ("capture",)


def test_run_on_capture_in_body_yaml_block_parses_to_capture_tuple() -> None:
    skill = parse_skill_body(
        "---\nname: s\nrun_on: capture\n---\n## Brief\nhi\n",
        rules=_P6,
    )
    assert skill is not None
    assert skill.run_on == ("capture",)


def test_run_on_yaml_list_and_comma_separated_string_parse_alike() -> None:
    # Each form yields ("capture",): case and spaces ignored, duplicates
    # collapsed, unknown surfaces dropped.
    assert parse_run_on(["capture"], run_on_surfaces=_RUN_ON_SURFACES) == ("capture",)
    assert parse_run_on("capture", run_on_surfaces=_RUN_ON_SURFACES) == ("capture",)
    assert parse_run_on("Capture , capture", run_on_surfaces=_RUN_ON_SURFACES) == (
        "capture",
    )
    assert parse_run_on(
        ["Capture", "CAPTURE", " capture "], run_on_surfaces=_RUN_ON_SURFACES
    ) == ("capture",)
    assert parse_run_on("capture, nope", run_on_surfaces=_RUN_ON_SURFACES) == (
        "capture",
    )
    assert parse_run_on(["capture", "nope"], run_on_surfaces=_RUN_ON_SURFACES) == (
        "capture",
    )
    for empty in (None, "", "  ", [], ["  "]):
        assert parse_run_on(empty, run_on_surfaces=_RUN_ON_SURFACES) == ()
    # The same normalisation through a parsed note.
    skill = parse_skill_body(
        "---\nname: s\nrun_on: Capture , capture\n---\n## Brief\nhi\n",
        rules=_P6,
    )
    assert skill is not None
    assert skill.run_on == ("capture",)


def test_missing_run_on_gives_empty_tuple() -> None:
    skill = parse_skill_body("---\nname: s\n---\n## Brief\nhi\n", rules=_P6)
    assert skill is not None
    assert skill.run_on == ()


def test_unknown_surface_is_dropped_and_lint_warns_unknown_run_on() -> None:
    body = _skill_body("marked-skill", "run_on: capture, nope\n")
    parsed = parse_skill_body(body, rules=_P6)
    assert parsed is not None
    assert parsed.run_on == ("capture",)
    issues = [i for i in text_issues(body, rules=_P6) if i["code"] == "unknown_run_on"]
    assert len(issues) == 1
    assert issues[0]["severity"] == "warning"
    assert "nope" in issues[0]["message"]
    assert all(surface in issues[0]["message"] for surface in _RUN_ON_SURFACES)


def test_known_surface_has_no_run_on_issue() -> None:
    for value in ("capture", "Capture", ["capture"]):
        body = _skill_body(
            "s",
            f"run_on: {value}\n" if isinstance(value, str) else "run_on: [capture]\n",
        )
        assert [
            i for i in text_issues(body, rules=_P6) if i["code"] == "unknown_run_on"
        ] == []
    # A missing key gives no issue either.
    assert [
        i
        for i in text_issues(_skill_body("s"), rules=_P6)
        if i["code"] == "unknown_run_on"
    ] == []


_MARKED = "---\nname: s\nrun_on: capture\n---\n## Brief\nx"


def test_no_configured_surfaces_drops_every_run_on_value() -> None:
    skill = parse_skill_body(_MARKED)
    assert skill is not None
    assert skill.run_on == ()


def test_no_surfaces_lints_unknown_run_on_as_unconfigured() -> None:
    issues = [i for i in text_issues(_MARKED) if i["code"] == "unknown_run_on"]
    assert len(issues) == 1
    assert "no run_on surfaces are configured" in issues[0]["message"]


MINIMAL = (
    "---\nname: pdf-processing\ndescription: Extract text from PDF files. "
    "Use when handling PDFs.\n---\nRead the PDF with pdftotext, then summarise "
    "each page.\n"
)


def _codes(body: str, rules: SkillRules | None = None) -> list[str]:
    return [i["code"] for i in text_issues(body, rules=rules or STANDARD_SKILL_RULES)]


def _named(name: str) -> str:
    return f"---\nname: {name}\ndescription: d\n---\nInstructions.\n"


def _with(**keys: str) -> str:
    lines = "".join(f"{key}: {value}\n" for key, value in keys.items())
    return f"---\n{lines}---\nInstructions.\n"


class TestStandardSkill:
    def test_a_minimal_standard_skill_has_no_issue(self) -> None:
        assert text_issues(MINIMAL) == []

    def test_the_pinceau6_rules_still_require_a_brief(self) -> None:
        assert "missing_brief" in _codes(MINIMAL, _P6)

    @pytest.mark.parametrize(
        "name",
        [
            "PDF--Processing",
            "-pdf",
            "pdf-",
            "a" * (NAME_MAX_CHARS + 1),
            "pdf_processing",
        ],
    )
    def test_a_name_outside_the_standard_is_an_invalid_name_error(
        self, name: str
    ) -> None:
        assert "invalid_name" in _codes(_named(name))

    def test_a_valid_standard_name_has_no_invalid_name_issue(self) -> None:
        assert "invalid_name" not in _codes(_named("pdf-processing2"))

    def test_a_description_over_the_limit_is_an_error(self) -> None:
        assert "description_too_long" in _codes(
            _with(name="s", description="d" * (DESCRIPTION_MAX_CHARS + 1))
        )
        assert "description_too_long" not in _codes(
            _with(name="s", description="d" * DESCRIPTION_MAX_CHARS)
        )

    def test_a_compatibility_over_the_limit_is_an_error(self) -> None:
        assert "compatibility_too_long" in _codes(
            _with(
                name="s",
                description="d",
                compatibility="c" * (COMPATIBILITY_MAX_CHARS + 1),
            )
        )

    def test_a_missing_description_is_an_error(self) -> None:
        body = _with(name="s", description="")
        assert "missing_description" in _codes(body)
        assert (
            next(
                i["severity"]
                for i in text_issues(body)
                if i["code"] == "missing_description"
            )
            == "error"
        )

    def test_the_body_keeps_the_instructions_of_a_standard_skill(self) -> None:
        skill = parse_skill_body(MINIMAL)
        assert skill is not None
        assert "Read the PDF with pdftotext" in skill.text
        assert skill.brief == ""

    def test_without_caps_a_long_section_is_kept_whole(self) -> None:
        body = f"---\nname: s\n---\n## Notes\n{'n' * 2000}\n"
        skill = parse_skill_body(body)
        assert skill is not None
        assert len(skill.sections["Notes"]) == 2000

    def test_with_caps_a_long_section_is_cut_to_the_limit(self) -> None:
        body = f"---\nname: s\n---\n## Notes\n{'n' * 2000}\n"
        skill = parse_skill_body(body, rules=_P6)
        assert skill is not None
        assert len(skill.sections["Notes"]) == SECTION_MAX_CHARS
