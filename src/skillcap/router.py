"""The pure `/skill` command router for chat messages.

A user asks for a skill as the FIRST token of a message — `/skill audit-design
focus on the nav` or the bare alias `/audit-design focus`. For an IMAGE skill
the user attaches a screenshot; a TEXT skill (its name in the injected
text-skill set) needs none. Code, never the model, decides what happens:
either a single instruction line goes in front of the user message telling the
agent to run the skill, the text skill routes without that line (the run
delivers its command block), or the user gets a notice and the agent run is
skipped. This module is pure: no I/O, no logging of message text; the
available skill names arrive as an injected callable so the caller controls
the listing, and the app-specific names, limits and notices arrive in a
:data:`RouterConfig`.
"""

from __future__ import annotations

import difflib
import re
import unicodedata
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from typing import Literal

#: Skill names (user-typed or listed) that do not match this are never a
#: trigger: paths like `/usr/bin` stay ordinary messages.
_SKILL_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")

#: Characters a normalised name maps onto `-` (smart dashes U+2010..U+2014,
#: minus U+2212, underscore); escapes keep ruff's RUF001 quiet about them.
_DASH_MAP = str.maketrans(dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2212_", "-"))

#: The two reserved command words; they are never aliases of a skill.
_RESERVED = ("skill", "skills")

#: A name from the available list containing one of these (or any control
#: character) could break the instruction line, so such a skill is treated as
#: not available and can never match.
_UNSAFE_NAME_CHARS = '"\\[]'

NOTICE_NO_VISION = (
    "This chat's model cannot see images, so a skill cannot be run on a screenshot."
)
NO_SKILLS_SENTENCE = "No skills are available."
#: Appended to the bare `/skill` / `/skills` listing so the user knows the
#: exact form that runs a skill; the mixed hint is used when at least one
#: listed skill is an image skill, the short one when all are text skills.
LISTING_HINT_MIXED = (
    "Type /skill <name> [request]; attach a screenshot for the skills "
    "marked screenshot."
)
LISTING_HINT_TEXT = "Type /skill <name> [request]."
FOCUS_DEFAULT = "general audit"
FOCUS_MAX_CHARS = 300


@dataclass(frozen=True)
class RouterConfig:
    """The application values the router cannot own: its image limits, the
    file-name sanitizer, the instruction line and the user-visible notices.
    `tool_wired` says whether the application's skill-running tool is
    available; the notice texts name it."""

    image_mime_types: frozenset[str]
    image_max_bytes: int
    safe_filename: Callable[[str | None], str]
    skill_line: Callable[[str, str, str, str], str]
    notice_tool_unwired: str
    notice_no_image: str
    notice_image_too_large: str


@dataclass(frozen=True)
class ChatImage:
    """One file attached to THE CURRENT message (files from earlier messages
    are never passed in, so they can never count as the skill's image)."""

    id: str
    filename: str | None
    mime_type: str | None
    size: int | None


@dataclass(frozen=True)
class SkillRoute:
    """The router's decision: `routed` carries the instruction line, `notice`
    the user-visible reply, `none` means the message stays untouched."""

    kind: Literal["none", "routed", "notice"]
    text: str = ""
    trigger: str = ""
    skill: str = ""
    file_id: str = ""
    skipped: tuple[str, ...] = ()
    outcome: str = "none"
    focus: str = ""


_NONE = SkillRoute(kind="none")


_FOCUS_REPLACE_MAP = str.maketrans(dict.fromkeys('"\\[]', " "))


def sanitize_focus(text: str) -> str:
    """A focus rendered safe for the single-line instruction: no
    control/format or line/paragraph separators, no quotes or square brackets
    (they would let the focus escape the quoted argument or add a line),
    whitespace collapsed, capped at :data:`FOCUS_MAX_CHARS`."""
    cleaned = "".join(
        ch
        for ch in text
        if unicodedata.category(ch)[0] != "C"
        and unicodedata.category(ch) not in ("Zl", "Zp")
    )
    cleaned = cleaned.translate(_FOCUS_REPLACE_MAP)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:FOCUS_MAX_CHARS].strip()


def normalise(text: str) -> str:
    """Name normalisation shared by the user token and the available list:
    NFKC, lowercase, dashes and underscores folded onto `-`."""
    return unicodedata.normalize("NFKC", text).lower().translate(_DASH_MAP)


def name_is_safe(name: str) -> bool:
    """Whether a name from the available list can appear in the instruction
    line: one with a quote, backslash, bracket or control character is
    treated as not available and can never match."""
    if any(
        ch in _UNSAFE_NAME_CHARS or unicodedata.category(ch)[0] == "C" for ch in name
    ):
        return False
    return bool(_SKILL_NAME_RE.fullmatch(normalise(name)))


def _available(skill_names: Sequence[str]) -> list[str]:
    """The usable entries of the available list, in the given order."""
    return [name for name in skill_names if name_is_safe(name)]


def _find_skill(arg: str, names: Sequence[str]) -> str | None:
    """The ORIGINAL available name whose normalised form equals the
    normalised user input, or None."""
    normalised = normalise(arg)
    for name in names:
        if normalise(name) == normalised:
            return name
    return None


def _usable_images(
    current_files: Sequence[ChatImage], config: RouterConfig
) -> list[ChatImage]:
    """The images of the current message the vision wiring accepts: bare mime
    in :attr:`RouterConfig.image_mime_types`, so PDFs and everything else do
    not count."""
    usable: list[ChatImage] = []
    for chat_image in current_files:
        mime = (chat_image.mime_type or "").split(";", 1)[0].strip().lower()
        if mime in config.image_mime_types:
            usable.append(chat_image)
    return usable


def _available_sentence(names: Sequence[str]) -> str:
    """The same names sentence for the listing and the unknown-skill notice."""
    if not names:
        return NO_SKILLS_SENTENCE
    return "Available skills: " + ", ".join(names) + "."


def _notice(outcome: str, text: str, trigger: str) -> SkillRoute:
    return SkillRoute(kind="notice", text=text, trigger=trigger, outcome=outcome)


def _unknown_notice(arg: str, names: Sequence[str]) -> SkillRoute:
    """The unknown-skill reply: never echoes the raw argument, but suggests a
    close match by its original name."""
    normalised = normalise(arg)
    matches = difflib.get_close_matches(
        normalised, [normalise(name) for name in names], n=1, cutoff=0.8
    )
    prefix = ""
    if matches:
        best = next(name for name in names if normalise(name) == matches[0])
        prefix = f"Did you mean {best}? "
    return _notice(
        "unknown_skill", f"Unknown skill. {prefix}{_available_sentence(names)}", "skill"
    )


def _routed(
    skill: str,
    focus: str,
    trigger: str,
    usable: Sequence[ChatImage],
    config: RouterConfig,
) -> SkillRoute:
    """The instruction line for a known skill whose image checks passed."""
    chosen = usable[0]
    file_id = str(chosen.id)
    skipped = tuple(config.safe_filename(image.filename) for image in usable[1:])
    safe_focus = sanitize_focus(focus) or FOCUS_DEFAULT
    text = config.skill_line(
        skill, file_id, safe_focus, config.safe_filename(chosen.filename)
    )
    if skipped:
        named = ", ".join(f'"{name}"' for name in skipped)
        text += f" Other images in this message were not audited: {named}."
    return SkillRoute(
        kind="routed",
        text=text,
        trigger=trigger,
        skill=skill,
        file_id=file_id,
        skipped=skipped,
        outcome="routed",
    )


def _check_images(
    skill: str,
    focus: str,
    trigger: str,
    current_files: Sequence[ChatImage],
    config: RouterConfig,
) -> SkillRoute:
    """The image checks of a known skill: a usable image, then its size."""
    usable = _usable_images(current_files, config)
    if not usable:
        return _notice("no_image", config.notice_no_image, trigger)
    first = usable[0]
    if first.size is not None and first.size > config.image_max_bytes:
        return _notice("image_too_large", config.notice_image_too_large, trigger)
    return _routed(skill, focus, trigger, usable, config)


def _known_skill(
    skill: str,
    focus: str,
    trigger: str,
    *,
    tool_wired: bool,
    vision: bool,
    current_files: Sequence[ChatImage],
    text_skills: Callable[[], Collection[str]],
    config: RouterConfig,
) -> SkillRoute:
    """Everything after a skill matched. A text skill routes immediately:
    no screenshot is needed. Otherwise, in this order: the tool is wired,
    the model sees images, the message carries a usable image of a sane
    size. The first failure is the notice the user gets."""
    if normalise(skill) in {normalise(name) for name in text_skills()}:
        return SkillRoute(
            kind="routed",
            text="",
            trigger=trigger,
            skill=skill,
            outcome="routed_text",
            focus=sanitize_focus(focus),
        )
    if not tool_wired:
        return _notice("tool_unwired", config.notice_tool_unwired, trigger)
    if not vision:
        return _notice("no_vision", NOTICE_NO_VISION, trigger)
    return _check_images(skill, focus, trigger, current_files, config)


def _skill_command(
    rest: str,
    names: Sequence[str],
    *,
    tool_wired: bool,
    vision: bool,
    current_files: Sequence[ChatImage],
    text_skills: Callable[[], Collection[str]],
    config: RouterConfig,
) -> SkillRoute:
    """`/skill <name> [focus]` and the bare `/skill` / `/skills` listing."""
    parts = rest.split(None, 1)
    if not parts:
        if not names:
            return _notice("list", NO_SKILLS_SENTENCE, "list")
        text_names = {normalise(name) for name in text_skills()}
        labelled = [
            f"{name} ({'text' if normalise(name) in text_names else 'screenshot'})"
            for name in names
        ]
        hint = (
            LISTING_HINT_TEXT
            if all(normalise(name) in text_names for name in names)
            else LISTING_HINT_MIXED
        )
        return _notice("list", f"{_available_sentence(labelled)} {hint}", "list")
    arg = parts[0]
    focus = parts[1] if len(parts) > 1 else ""
    if not _SKILL_NAME_RE.fullmatch(normalise(arg)):
        return _unknown_notice(arg, names)
    skill = _find_skill(arg, names)
    if skill is None:
        return _unknown_notice(arg, names)
    return _known_skill(
        skill,
        focus,
        "skill",
        tool_wired=tool_wired,
        vision=vision,
        current_files=current_files,
        text_skills=text_skills,
        config=config,
    )


def route_skill_command(
    message: str,
    *,
    skill_names: Callable[[], Sequence[str]],
    current_files: Sequence[ChatImage],
    tool_wired: bool,
    vision: bool,
    text_skills: Callable[[], Collection[str]] = lambda: (),
    config: RouterConfig,
) -> SkillRoute:
    """Decide what a chat message with a leading `/skill` command does.

    Zero cost when there is no trigger: a message that does not start with
    `/` returns `kind="none"` without calling *skill_names*, which is called
    at most once per invocation. A `/<word>` that matches no available skill
    is not a trigger either, so paths like `/usr/bin is missing` stay
    untouched. *text_skills* returns the names of the text skills; it is
    called at most once, either to annotate the bare listing or after a skill
    name has matched.
    """
    stripped = message.lstrip()
    if not stripped.startswith("/"):
        return _NONE
    head = stripped.split(None, 1)
    first = normalise(head[0])
    rest = head[1] if len(head) > 1 else ""
    if not first.startswith("/"):
        return _NONE
    token = first[1:]
    names = _available(list(skill_names()))
    if token in _RESERVED:
        return _skill_command(
            rest,
            names,
            tool_wired=tool_wired,
            vision=vision,
            current_files=current_files,
            text_skills=text_skills,
            config=config,
        )
    if not _SKILL_NAME_RE.fullmatch(token):
        return _NONE
    skill = _find_skill(token, names)
    if skill is None:
        return _NONE
    return _known_skill(
        skill,
        rest,
        "alias",
        tool_wired=tool_wired,
        vision=vision,
        current_files=current_files,
        text_skills=text_skills,
        config=config,
    )
