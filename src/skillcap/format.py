"""The shape of a skill note, shared by the run-time loader and the lint tool.

A skill is SKILL.md text in a note: a leading YAML block with ``name`` and
``description`` and an optional ``input`` (``image`` or ``text``), a
``## Brief`` part and any number of ``## <section>`` parts. Run time truncates
to the caps below (and logs it); the lint reports the same overruns before a
run so the author can fix them. The vocabulary of the optional ``run_on`` key
is injected by the host application as ``run_on_surfaces``.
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

BRIEF_HEADING = "brief"
_SECTION_RE = re.compile(r"^##\s+(\S.*?)\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_WIKILINK_RE = re.compile(r"\[\[[^\[\]\n]+\]\]")


@dataclass(frozen=True)
class ParsedSkill:
    name: str
    description: str
    brief: str
    sections: dict[str, str] = field(default_factory=dict)
    input_kind: str = SKILL_INPUT_DEFAULT
    run_on: tuple[str, ...] = ()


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


def text_issues(
    body: str,
    frontmatter: Iterable[Any] | None = None,
    *,
    run_on_surfaces: Iterable[str] = (),
) -> list[dict[str, Any]]:
    """The lint issues that need only the note's text: missing name,
    description or brief, an oversized brief, section or whole note, and
    wikilinks. Checks that need a database (slug, duplicate name, diagrams)
    live in the host application; the offline skill harness runs just these."""
    front, parts = skill_parts(body, frontmatter)
    issues: list[dict[str, Any]] = []
    if not str(front.get("name") or "").strip():
        issues.append(
            _issue(
                "missing_name",
                "error",
                "The front matter has no `name`: the loader ignores the note.",
            )
        )
    if not str(front.get("description") or "").strip():
        issues.append(
            _issue(
                "missing_description",
                "warning",
                "The front matter has no `description`.",
            )
        )
    raw_input = str(front.get("input") or "").strip()
    if raw_input and raw_input.lower() not in SKILL_INPUT_KINDS:
        issues.append(
            _issue(
                "unknown_input_kind",
                "warning",
                f"`input` is {raw_input!r}; valid kinds are "
                f"{', '.join(SKILL_INPUT_KINDS)}. A run treats the skill as an "
                "image skill.",
            )
        )
    surfaces = tuple(run_on_surfaces)
    _known, dropped = _normalise_run_on(front.get("run_on"), run_on_surfaces=surfaces)
    if dropped:
        valid = (
            f"valid surfaces are {', '.join(surfaces)}."
            if surfaces
            else "no run_on surfaces are configured."
        )
        issues.append(
            _issue(
                "unknown_run_on",
                "warning",
                f"`run_on` has {', '.join(repr(value) for value in dropped)}; " + valid,
            )
        )
    brief = next(
        (text for heading, text in parts.items() if heading.lower() == BRIEF_HEADING),
        None,
    )
    if brief is None or not brief.strip():
        issues.append(
            _issue(
                "missing_brief",
                "error",
                "There is no non-empty `## Brief`: nothing would be added to the prompt.",
            )
        )
    elif len(brief.strip()) > BRIEF_MAX_CHARS:
        issues.append(
            _issue(
                "brief_too_long",
                "error",
                f"`## Brief` is {len(brief.strip())} characters; a run keeps "
                f"only the first {BRIEF_MAX_CHARS}.",
            )
        )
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
    run_on_surfaces: Iterable[str] = (),
) -> ParsedSkill | None:
    """The skill held by a note's *body* and *frontmatter* entries, capped, or
    ``None`` without a ``name``."""
    front, parts = skill_parts(body, frontmatter)
    name = str(front.get("name") or "").strip()
    if not name:
        return None
    brief = ""
    sections: dict[str, str] = {}
    for heading, text in parts.items():
        if heading.lower() == BRIEF_HEADING:
            brief = _cap(text, BRIEF_MAX_CHARS, f"{name!r} brief")
        else:
            sections[heading] = _cap(
                text, SECTION_MAX_CHARS, f"{name!r} section {heading!r}"
            )
    kind = str(front.get("input") or "").strip().lower()
    return ParsedSkill(
        name=name,
        description=str(front.get("description") or "").strip(),
        brief=brief,
        sections=sections,
        input_kind=kind if kind in SKILL_INPUT_KINDS else SKILL_INPUT_DEFAULT,
        run_on=parse_run_on(front.get("run_on"), run_on_surfaces=run_on_surfaces),
    )
