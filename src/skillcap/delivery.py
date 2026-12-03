"""Delivers a skill's brief into an agent's system prompt or a ``/skill``
command block, with the host's loading, availability and provenance injected
as hooks so the package stays free of any application coupling.

Every attempt, loaded or skipped, becomes one record keyed ``agent``,
``skill``, ``mode``, ``status``, then ``reason`` or the provenance and
``chars``.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from skillcap.format import ParsedSkill
from skillcap.router import sanitize_focus

logger = logging.getLogger(__name__)

#: Brief appended to the agent's system prompt.
MODE_PROMPT = "prompt"

#: A ``/skill`` command block in the user message.
MODE_COMMAND = "command"


def _no_sections(word: str) -> str | None:
    return None


def skill_record(
    agent: str, skill: str, status: str, *, mode: str = MODE_PROMPT, **extra: Any
) -> dict[str, Any]:
    """One delivery record: who, what, mode, status, then *extra*."""
    return {
        "agent": agent,
        "skill": skill,
        "mode": mode,
        "status": status,
        **extra,
    }


def command_skill_block(
    skill: ParsedSkill,
    topic: str,
    section_filter: Callable[[str], str | None] = _no_sections,
) -> str:
    """The ``/skill`` command block for *skill*: the name marker, the brief,
    the sections *section_filter* maps their heading to a value for (all of
    them when the topic names none, never a filtered-out section), and the
    sanitized topic as the request."""
    parts = [f"[Skill: {skill.name}]", skill.brief]
    language_sections = {
        heading: section_filter(heading.lower())
        for heading in skill.sections
        if section_filter(heading.lower()) is not None
    }
    topic_words = set(re.findall(r"[a-z0-9]+", topic.lower()))
    named = {
        value for word in topic_words if (value := section_filter(word)) is not None
    }
    for heading, language in language_sections.items():
        if named and language not in named:
            continue
        parts.append(f"## {heading}\n{skill.sections[heading]}")
    request = sanitize_focus(topic)
    if request:
        parts.append(f"Request: {request}")
    return "\n\n".join(parts)


def with_skill_briefs(system_prompt: str, briefs: Iterable[Any]) -> str:
    """*system_prompt* followed by each brief (unchanged without any)."""
    parts = [system_prompt]
    parts.extend(f"[Skill: {skill.name}]\n{skill.brief}" for skill in briefs)
    return "\n\n".join(parts)


class SkillDelivery[S: ParsedSkill]:
    """Resolves each skill once per run and delivers it, through the hooks the
    host injects, as briefs or a command block; one record per attempt."""

    def __init__(
        self,
        *,
        tool_skills: Mapping[str, str],
        load_skill: Callable[[Any, str], S | None],
        unavailable: Callable[[], str | None] = lambda: None,
        section_filter: Callable[[str], str | None] = _no_sections,
        provenance: Callable[[S], dict[str, Any]] = lambda skill: {},
    ) -> None:
        self.tool_skills = tool_skills
        self._load_skill = load_skill
        self._unavailable = unavailable
        self._section_filter = section_filter
        self._provenance = provenance

    def resolve(
        self, context: Any, name: str, cache: dict[str, tuple[S | None, str]]
    ) -> tuple[S | None, str]:
        """The skill *name* and, when it cannot be used, why (loaded once
        per run)."""
        if name in cache:
            return cache[name]
        result: tuple[S | None, str]
        reason = self._unavailable()
        if reason is not None:
            result = (None, reason)
        else:
            skill = self._load_skill(context, name)
            if skill is None:
                result = (None, "not found, not visible, or not a valid skill note")
            elif skill.name != name:
                result = (None, f"the note declares the name {skill.name!r}")
            elif not skill.brief:
                result = (None, "the skill has no ## Brief")
            else:
                result = (skill, "")
        cache[name] = result
        return result

    def command_skill_delivery(
        self,
        context: Any,
        name: str,
        agent: str,
        topic: str,
        records: list[dict[str, Any]],
        cache: dict[str, tuple[S | None, str]],
    ) -> str:
        """The command block for the skill *name* for *agent*, appending one
        record per attempt to *records*; empty string when it cannot be used."""
        skill, reason = self.resolve(context, name, cache)
        if skill is None:
            logger.info("skill %s not injected into %s: %s", name, agent, reason)
            records.append(
                skill_record(agent, name, "skipped", mode=MODE_COMMAND, reason=reason)
            )
            return ""
        block = command_skill_block(skill, topic, self._section_filter)
        records.append(
            skill_record(
                agent,
                name,
                "injected",
                mode=MODE_COMMAND,
                **self._provenance(skill),
                chars=len(block),
            )
        )
        return block

    def skill_briefs(
        self,
        context: Any,
        agent_name: str,
        tool_names: Iterable[str],
        records: list[dict[str, Any]],
        cache: dict[str, tuple[S | None, str]],
    ) -> list[S]:
        """The skills *agent_name* gets for the tools it names, appending one
        record per skill to *records*."""
        names = [
            self.tool_skills[tool]
            for tool in dict.fromkeys(tool_names)
            if tool in self.tool_skills
        ]
        briefs: list[S] = []
        for name in dict.fromkeys(names):
            skill, reason = self.resolve(context, name, cache)
            if skill is None:
                logger.info(
                    "skill %s not injected into %s: %s", name, agent_name, reason
                )
                records.append(skill_record(agent_name, name, "skipped", reason=reason))
                continue
            briefs.append(skill)
            records.append(
                skill_record(
                    agent_name,
                    name,
                    "injected",
                    **self._provenance(skill),
                    chars=len(skill.brief),
                )
            )
        return briefs
