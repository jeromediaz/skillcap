"""Tests for the generic one-shot skill runner with stub hooks.

Covers the check order of both runs (the model first, the availability hook
before the loader, the skill before the input/fetch), the input cap and its
ceiling, the timeout/error/empty mapping, the byte cap, the framing, and the
provenance of the success path.
"""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import Awaitable, Callable
from typing import Any

from skillcap.format import ParsedSkill
from skillcap.run import (
    CHAT_EMPTY,
    CHAT_ERROR,
    CHAT_TIMEOUT,
    DEFAULT_MAX_TEXT_CHARS,
    MAX_TEXT_CHARS_CEILING,
    REASON_NO_INPUT,
    REASON_NO_MODEL,
    REASON_NO_VISION,
    REASON_SKILL_UNAVAILABLE,
    REASON_SKILLS_OFF,
    REASON_TOO_LARGE,
    ChatOutcome,
    ImageInput,
    RunMessages,
    SkillCallResult,
    SkillProvenance,
    SkillRunner,
    skill_text_prompt,
)

_SKILL = "s"
_TEXT = "Note A.\nNote B."


def _skill(name: str = _SKILL, brief: str = "b") -> ParsedSkill:
    return ParsedSkill(name=name, description="d", brief=brief)


class _Chat:
    """`ChatFn` stand-in recording what the runner sent."""

    def __init__(self, outcome: ChatOutcome) -> None:
        self.outcome = outcome
        self.calls: list[tuple[str, bytes | None, str | None, float]] = []

    async def __call__(
        self, text: str, image: bytes | None, image_mime: str | None, timeout_s: float
    ) -> ChatOutcome:
        self.calls.append((text, image, image_mime, timeout_s))
        return self.outcome


class _Loader:
    """`load_skill` hook recording calls."""

    def __init__(self, skill: ParsedSkill | None) -> None:
        self.skill = skill
        self.calls: list[str] = []

    def __call__(self, context: Any, name: str) -> ParsedSkill | None:
        self.calls.append(name)
        return self.skill


def _runner(
    skill: ParsedSkill | None,
    *,
    unavailable: Callable[[], str | None] = lambda: None,
    frame_answer: Callable[[str, str], str] = lambda name, text: text,
    image_max_bytes: int | None = None,
) -> tuple[SkillRunner[ParsedSkill], _Loader]:
    loader = _Loader(skill)
    return (
        SkillRunner(
            load_skill=loader,
            skill_text=lambda s: s.brief,
            skill_question=lambda s, f, r: f"{s.brief} {f}{' R' if r else ''}",
            provenance=lambda s: ("note-1", "abc"),
            unavailable=unavailable,
            frame_answer=frame_answer,
            image_max_bytes=image_max_bytes,
        ),
        loader,
    )


def _text_run(
    runner: SkillRunner[ParsedSkill],
    chat: _Chat | None,
    *,
    skill: str = _SKILL,
    text: str = _TEXT,
    max_text_chars: int = DEFAULT_MAX_TEXT_CHARS,
) -> SkillCallResult:
    return asyncio.run(
        runner.run_on_text(
            None,
            chat=chat,
            model_id="llm-7",
            skill=skill,
            text=text,
            max_text_chars=max_text_chars,
            timeout_s=12.0,
        )
    )


def _image_run(
    runner: SkillRunner[ParsedSkill],
    chat: _Chat | None,
    fetch_image: Callable[[], Awaitable[ImageInput | SkillCallResult]],
    *,
    supports_vision: bool = True,
    skill: str = _SKILL,
    ask_region: bool = False,
) -> SkillCallResult:
    return asyncio.run(
        runner.run_on_image(
            None,
            chat=chat,
            supports_vision=supports_vision,
            model_id="llm-7",
            skill=skill,
            fetch_image=fetch_image,
            timeout_s=12.0,
            ask_region=ask_region,
        )
    )


def _fetch(
    image: ImageInput | SkillCallResult,
) -> tuple[Callable[[], Awaitable[Any]], list[str]]:
    calls: list[str] = []

    async def fetch() -> Any:
        calls.append("fetch")
        return image

    return fetch, calls


_IMAGE = ImageInput(
    data=b"png!", mime="image/png", attachment_id="att-1", filename="a.png"
)


class TestRunOnText:
    def test_no_chat_refuses_before_the_loader(self) -> None:
        runner, loader = _runner(_skill())

        result = _text_run(runner, None)

        assert result.reason == REASON_NO_MODEL
        assert result.failure == RunMessages().no_model_text
        assert loader.calls == []

    def test_unavailable_message_skips_the_loader(self) -> None:
        runner, loader = _runner(_skill(), unavailable=lambda: "skills are off")

        result = _text_run(runner, _Chat(ChatOutcome("x")))

        assert result.reason == REASON_SKILLS_OFF
        assert result.failure == "skills are off"
        assert loader.calls == []

    def test_unknown_skill_and_renamed_skill_are_unavailable(self) -> None:
        runner, _ = _runner(None)
        assert (
            _text_run(runner, _Chat(ChatOutcome("x"))).reason
            == REASON_SKILL_UNAVAILABLE
        )

        runner, _ = _runner(_skill(name="other"))
        result = _text_run(runner, _Chat(ChatOutcome("x")))
        assert result.reason == REASON_SKILL_UNAVAILABLE
        assert result.failure == RunMessages().skill_unavailable.format(skill=_SKILL)

    def test_empty_skill_text_is_unavailable(self) -> None:
        runner, _ = _runner(_skill(brief=""))

        result = _text_run(runner, _Chat(ChatOutcome("x")))

        assert result.reason == REASON_SKILL_UNAVAILABLE
        assert result.failure == RunMessages().skill_empty.format(skill=_SKILL)

    def test_blank_input_never_calls_the_model(self) -> None:
        runner, _ = _runner(_skill())
        chat = _Chat(ChatOutcome("x"))

        result = _text_run(runner, chat, text="   \n")

        assert result.reason == REASON_NO_INPUT
        assert result.failure == RunMessages().no_input
        assert chat.calls == []

    def test_three_failure_reasons_are_distinct(self) -> None:
        runner, _ = _runner(_skill())
        messages = RunMessages()

        timed_out = _text_run(
            runner, _Chat(ChatOutcome("", CHAT_TIMEOUT, "TimeoutError: x"))
        )
        errored = _text_run(runner, _Chat(ChatOutcome("", CHAT_ERROR, "ValueError: y")))
        blank = _text_run(runner, _Chat(ChatOutcome("", CHAT_EMPTY)))

        assert {timed_out.reason, errored.reason, blank.reason} == {
            CHAT_TIMEOUT,
            CHAT_ERROR,
            CHAT_EMPTY,
        }
        assert timed_out.failure == messages.text_failed.format(
            skill=_SKILL, error="TimeoutError: x"
        )
        assert errored.failure == messages.text_failed.format(
            skill=_SKILL, error="ValueError: y"
        )
        assert blank.failure == messages.text_no_answer.format(skill=_SKILL)

    def test_input_cut_to_the_cap(self) -> None:
        runner, _ = _runner(_skill())
        chat = _Chat(ChatOutcome("a"))

        result = _text_run(runner, chat, text="x" * 50, max_text_chars=20)

        assert chat.calls[0][0].endswith("x" * 20)
        assert "x" * 21 not in chat.calls[0][0]
        assert result.provenance is not None
        assert result.provenance.max_text_chars == 20

    def test_cap_is_clamped_to_the_ceiling(self) -> None:
        runner, _ = _runner(_skill())
        chat = _Chat(ChatOutcome("a"))

        result = _text_run(runner, chat, text="x" * 30, max_text_chars=10**9)

        assert result.provenance is not None
        assert result.provenance.max_text_chars == MAX_TEXT_CHARS_CEILING
        assert skill_text_prompt("b", "x" * 30) in chat.calls[0][0]

    def test_success_frames_the_answer_and_fills_provenance(self) -> None:
        runner, _ = _runner(
            _skill(), frame_answer=lambda name, text: f"[{name}] {text}"
        )
        chat = _Chat(ChatOutcome("Merged."))

        result = _text_run(runner, chat)

        assert result.answer == "[s] Merged."
        assert result.failure == ""
        assert result.reason == ""
        assert result.provenance == SkillProvenance(
            skill_name=_SKILL,
            skill_note_id="note-1",
            sha256="abc",
            model_id="llm-7",
            attachment_id=None,
            max_text_chars=DEFAULT_MAX_TEXT_CHARS,
        )
        assert chat.calls[0][1:] == (None, None, 12.0)


class TestRunOnImage:
    def test_no_chat_refuses(self) -> None:
        runner, loader = _runner(_skill())
        fetch, _ = _fetch(_IMAGE)

        result = _image_run(runner, None, fetch)

        assert result.reason == REASON_NO_MODEL
        assert result.failure == RunMessages().no_model_image
        assert loader.calls == []

    def test_no_vision_refuses(self) -> None:
        runner, loader = _runner(_skill())
        fetch, _ = _fetch(_IMAGE)

        result = _image_run(
            runner, _Chat(ChatOutcome("x")), fetch, supports_vision=False
        )

        assert result.reason == REASON_NO_VISION
        assert result.failure == RunMessages().no_vision
        assert loader.calls == []

    def test_unavailable_skill_never_fetches(self) -> None:
        runner, _ = _runner(None)
        fetch, calls = _fetch(_IMAGE)

        result = _image_run(runner, _Chat(ChatOutcome("x")), fetch)

        assert result.reason == REASON_SKILL_UNAVAILABLE
        assert calls == []

    def test_failure_result_from_fetch_is_returned_as_is(self) -> None:
        runner, _ = _runner(_skill())
        failure = SkillCallResult(None, "nope", "no_attachment")
        chat = _Chat(ChatOutcome("x"))
        fetch, _ = _fetch(failure)

        result = _image_run(runner, chat, fetch)

        assert result is failure
        assert chat.calls == []

    def test_over_byte_cap_refuses(self) -> None:
        runner, _ = _runner(_skill(), image_max_bytes=3)
        chat = _Chat(ChatOutcome("x"))
        fetch, _ = _fetch(_IMAGE)

        result = _image_run(runner, chat, fetch)

        assert result.reason == REASON_TOO_LARGE
        assert result.failure == RunMessages().image_too_large.format(
            filename="a.png", size=4, limit=3
        )
        assert chat.calls == []

    def test_success_sends_question_and_bytes(self) -> None:
        runner, _ = _runner(
            _skill(), frame_answer=lambda name, text: f"[{name}] {text}"
        )
        chat = _Chat(ChatOutcome("A drawing."))
        fetch, _ = _fetch(_IMAGE)

        result = _image_run(runner, chat, fetch, ask_region=True)

        assert chat.calls == [("b  R", b"png!", "image/png", 12.0)]
        assert result.answer == "[s] A drawing."
        assert result.provenance == SkillProvenance(
            skill_name=_SKILL,
            skill_note_id="note-1",
            sha256="abc",
            model_id="llm-7",
            attachment_id="att-1",
        )


def test_provenance_fields() -> None:
    assert [f.name for f in dataclasses.fields(SkillProvenance)] == [
        "skill_name",
        "skill_note_id",
        "sha256",
        "model_id",
        "attachment_id",
        "max_text_chars",
    ]
