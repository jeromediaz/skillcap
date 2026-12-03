"""Parse and lint SKILL.md text.

A skill is a leading YAML block with ``name`` and ``description`` followed by
free Markdown (the agentskills.io format). :class:`SkillRules` can add a
stricter dialect for small models: a mandatory ``## Brief``, size caps on the
brief and each ``## <section>`` (run time truncates, the lint reports the
overrun first), and the optional ``input`` and ``run_on`` keys.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from skillcap.frontmatter import parse_frontmatter

logger = logging.getLogger(__name__)

#: Longest ``## Brief`` kept, in characters.
BRIEF_MAX_CHARS = 800
#: Longest ``## <section>`` part kept, in characters.
SECTION_MAX_CHARS = 1500
#: Advisory size of a whole skill note (the lint warns; nothing truncates it).
WHOLE_MAX_CHARS = 8000
#: Valid values of the optional front matter key ``input``.
SKILL_INPUT_KINDS = ("image", "text")
#: The input kind a run assumes when ``input`` is missing, empty or unknown.
SKILL_INPUT_DEFAULT: str = "image"
#: Longest standard ``name``, in characters.
NAME_MAX_CHARS = 64
#: Longest standard ``description``, in characters.
DESCRIPTION_MAX_CHARS = 1024
#: Longest standard ``compatibility``, in characters.
COMPATIBILITY_MAX_CHARS = 500

BRIEF_HEADING = "brief"
_SECTION_RE = re.compile(r"^##\s+(\S.*?)\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_WIKILINK_RE = re.compile(r"\[\[[^\[\]\n]+\]\]")
# Lowercase letters and digits, with single hyphens only between them.
_NAME_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


@dataclass(frozen=True)
class ParsedSkill:
    name: str
    description: str
    brief: str
    sections: dict[str, str] = field(default_factory=dict)
    input_kind: str = SKILL_INPUT_DEFAULT
    run_on: tuple[str, ...] = ()
    #: The whole body after the front matter, never capped.
    text: str = ""


@dataclass(frozen=True)
class SkillRules:
    """The lint and parse rules of one dialect of the skill format."""

    spec_names: bool = True
    require_brief: bool = False
    caps: bool = False
    wikilinks: bool = False
    input_kinds: tuple[str, ...] = ()
    run_on_surfaces: tuple[str, ...] = ()


#: The rules of the standard SKILL.md format (agentskills.io specification).
STANDARD_SKILL_RULES = SkillRules()


def skill_parts(
    body: str, frontmatter: Iterable[Any] | None = None
) -> tuple[dict[str, Any], dict[str, str]]:
    """``(front matter, {heading: text})`` of a skill note, uncapped. The front
    matter is the note's frontmatter entries (``key``/``value`` pairs, what the
    Atelier UI edits), overlaid on a leading YAML block of the body when
    there is one. A ``## `` line inside a code fence is content, not a
    heading."""
    front, rest = parse_frontmatter(body)
    for entry in frontmatter or ():
        front[entry.key] = entry.value
    parts: dict[str, list[str]] = {}
    current: list[str] | None = None
    in_fence = False
    for line in rest.splitlines():
        if _FENCE_RE.match(line):
            in_fence = not in_fence
        match = None if in_fence else _SECTION_RE.match(line)
        if match:
            current = parts.setdefault(match.group(1), [])
        elif current is not None:
            current.append(line)
    return front, {heading: "\n".join(lines) for heading, lines in parts.items()}


def wikilink_lines(body: str) -> list[int]:
    """1-based lines of *body* holding a ``[[wikilink]]`` outside code fences
    (inside a fence a rename never rewrites them)."""
    lines: list[int] = []
    in_fence = False
    for number, line in enumerate(body.splitlines(), start=1):
        if _FENCE_RE.match(line):
            in_fence = not in_fence
        elif not in_fence and _WIKILINK_RE.search(line):
            lines.append(number)
    return lines


def _issue(code: str, severity: str, message: str, **extra: Any) -> dict[str, Any]:
    return {"code": code, "severity": severity, "message": message, **extra}


def _name_rule(value: str) -> str | None:
    """Why *value* is not a valid standard skill name, or ``None``."""
    if len(value) > NAME_MAX_CHARS:
        return f"it is {len(value)} characters; the limit is {NAME_MAX_CHARS}"
    if not value:
        return "it is empty"
    if value.startswith("-"):
        return "it starts with a hyphen"
    if value.endswith("-"):
        return "it ends with a hyphen"
    if "--" in value:
        return "it contains two consecutive hyphens"
    if not _NAME_RE.fullmatch(value):
        return "only lowercase letters, digits and hyphens are allowed"
    return None


def _normalise_run_on(
    raw: Any, *, run_on_surfaces: Iterable[str] = ()
) -> tuple[tuple[str, ...], list[str]]:
    """``(known, dropped)`` surfaces from a ``run_on`` value: a YAML list or a
    comma-separated string, each item stripped and lowercased, empties and
    duplicates removed, known surfaces kept in first-seen order."""
    surfaces = tuple(run_on_surfaces)
    items = raw if isinstance(raw, (list, tuple)) else str(raw or "").split(",")
    known: list[str] = []
    dropped: list[str] = []
    seen: set[str] = set()
    for item in items:
        value = str(item).strip().lower()
        if not value or value in seen:
            continue
        seen.add(value)
        if value in surfaces:
            known.append(value)
        else:
            dropped.append(value)
    return tuple(known), dropped


def parse_run_on(raw: Any, *, run_on_surfaces: Iterable[str] = ()) -> tuple[str, ...]:
    """The known surfaces of a ``run_on`` front matter value (see
    :func:`_normalise_run_on`)."""
    return _normalise_run_on(raw, run_on_surfaces=run_on_surfaces)[0]


def _front_matter_issues(
    front: dict[str, Any], rules: SkillRules
) -> list[dict[str, Any]]:
    """The issues of the front matter keys: ``name``, ``description``,
    ``compatibility`` and ``input``."""
    issues: list[dict[str, Any]] = []
    name = str(front.get("name") or "").strip()
    description = str(front.get("description") or "").strip()
    if not name:
        issues.append(
            _issue(
                "missing_name",
                "error",
                "The front matter has no `name`: the loader ignores the note.",
            )
        )
    elif rules.spec_names:
        reason = _name_rule(name)
        if reason:
            issues.append(
                _issue(
                    "invalid_name",
                    "error",
                    f"The `name` {name!r} is not valid: {reason}.",
                )
            )
    if not description:
        issues.append(
            _issue(
                "missing_description",
                "error" if rules.spec_names else "warning",
                "The front matter has no `description`.",
            )
        )
    elif rules.spec_names and len(description) > DESCRIPTION_MAX_CHARS:
        issues.append(
            _issue(
                "description_too_long",
                "error",
                f"`description` is {len(description)} characters; the limit is "
                f"{DESCRIPTION_MAX_CHARS}.",
            )
        )
    compatibility = str(front.get("compatibility") or "").strip()
    if (
        rules.spec_names
        and compatibility
        and len(compatibility) > COMPATIBILITY_MAX_CHARS
    ):
        issues.append(
            _issue(
                "compatibility_too_long",
                "error",
                f"`compatibility` is {len(compatibility)} characters; the limit "
                f"is {COMPATIBILITY_MAX_CHARS}.",
            )
        )
    input_kinds = rules.input_kinds
    raw_input = str(front.get("input") or "").strip()
    if input_kinds and raw_input and raw_input.lower() not in input_kinds:
        issues.append(
            _issue(
                "unknown_input_kind",
                "warning",
                f"`input` is {raw_input!r}; valid kinds are "
                f"{', '.join(input_kinds)}. A run treats the skill as an "
                "image skill.",
            )
        )
    return issues


def _run_on_issue(front: dict[str, Any], rules: SkillRules) -> dict[str, Any] | None:
    """The ``unknown_run_on`` warning for the note's ``run_on`` value."""
    surfaces = rules.run_on_surfaces
    _known, dropped = _normalise_run_on(front.get("run_on"), run_on_surfaces=surfaces)
    if not dropped:
        return None
    valid = (
        f"valid surfaces are {', '.join(surfaces)}."
        if surfaces
        else "no run_on surfaces are configured."
    )
    return _issue(
        "unknown_run_on",
        "warning",
        f"`run_on` has {', '.join(repr(value) for value in dropped)}; " + valid,
    )


def _size_issues(
    body: str, parts: dict[str, str], brief: str | None, rules: SkillRules
) -> list[dict[str, Any]]:
    """The issues of an oversized brief, section or whole note."""
    issues: list[dict[str, Any]] = []
    if rules.require_brief and not (brief or "").strip():
        issues.append(
            _issue(
                "missing_brief",
                "error",
                "There is no non-empty `## Brief`: nothing would be added to the prompt.",
            )
        )
    elif rules.caps and brief and len(brief.strip()) > BRIEF_MAX_CHARS:
        issues.append(
            _issue(
                "brief_too_long",
                "error",
                f"`## Brief` is {len(brief.strip())} characters; a run keeps "
                f"only the first {BRIEF_MAX_CHARS}.",
            )
        )
    if not rules.caps:
        return issues
    for heading, text in parts.items():
        if heading.lower() != BRIEF_HEADING and len(text.strip()) > SECTION_MAX_CHARS:
            issues.append(
                _issue(
                    "section_too_long",
                    "error",
                    f"`## {heading}` is {len(text.strip())} characters; a run "
                    f"keeps only the first {SECTION_MAX_CHARS}.",
                    section=heading,
                )
            )
    if len(body) > WHOLE_MAX_CHARS:
        issues.append(
            _issue(
                "skill_too_long",
                "warning",
                f"The note is {len(body)} characters; keep a skill under {WHOLE_MAX_CHARS}.",
            )
        )
    return issues


def text_issues(
    body: str,
    frontmatter: Iterable[Any] | None = None,
    *,
    rules: SkillRules = STANDARD_SKILL_RULES,
) -> list[dict[str, Any]]:
    """The lint issues that need only the note's text: missing name,
    description or brief, an oversized brief, section or whole note, and
    wikilinks. Checks that need a database (slug, duplicate name, diagrams)
    live in the host application; the offline skill harness runs just these."""
    front, parts = skill_parts(body, frontmatter)
    brief = next(
        (text for heading, text in parts.items() if heading.lower() == BRIEF_HEADING),
        None,
    )
    issues = _front_matter_issues(front, rules)
    run_on = _run_on_issue(front, rules)
    if run_on:
        issues.append(run_on)
    issues.extend(_size_issues(body, parts, brief, rules))
    if rules.wikilinks:
        issues.extend(
            _issue(
                "wikilink",
                "error",
                "A [[wikilink]] outside a code fence: renaming that note would "
                "rewrite this skill.",
                line=line,
            )
            for line in wikilink_lines(body)
        )
    return issues


def _cap(text: str, limit: int, what: str) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    logger.warning(
        "skill %s truncated from %d to %d characters", what, len(text), limit
    )
    return text[:limit].rstrip()


def parse_skill_body(
    body: str,
    frontmatter: Iterable[Any] | None = None,
    *,
    rules: SkillRules = STANDARD_SKILL_RULES,
) -> ParsedSkill | None:
    """The skill held by a note's *body* and *frontmatter* entries, capped
    when ``rules.caps``, or ``None`` without a ``name``."""
    front, parts = skill_parts(body, frontmatter)
    # The raw text after the front matter block: a standard skill's
    # instructions are plain body text, not ``## `` sections.
    _front, rest = parse_frontmatter(body)
    name = str(front.get("name") or "").strip()
    if not name:
        return None
    brief = ""
    sections: dict[str, str] = {}
    for heading, text in parts.items():
        if heading.lower() == BRIEF_HEADING:
            brief = (
                _cap(text, BRIEF_MAX_CHARS, f"{name!r} brief")
                if rules.caps
                else text.strip()
            )
        else:
            sections[heading] = (
                _cap(text, SECTION_MAX_CHARS, f"{name!r} section {heading!r}")
                if rules.caps
                else text.strip()
            )
    kind = str(front.get("input") or "").strip().lower()
    return ParsedSkill(
        name=name,
        description=str(front.get("description") or "").strip(),
        brief=brief,
        sections=sections,
        input_kind=(
            kind
            if kind in (rules.input_kinds or SKILL_INPUT_KINDS)
            else SKILL_INPUT_DEFAULT
        ),
        run_on=parse_run_on(front.get("run_on"), run_on_surfaces=rules.run_on_surfaces),
        text=rest.strip(),
    )
