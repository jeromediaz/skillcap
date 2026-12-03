"""Applies one skill to one piece of text or one image in a single model
call, with the host's loading, availability, prompting and model call
injected as hooks so the package stays free of any application coupling.

The host supplies a :class:`ChatFn` adapter around its own one-shot model
call; the runner never imports a model library. Every failure is a
:class:`SkillCallResult` with a message and a reason constant; nothing
raises (a ``fetch_image`` exception is the host's job).
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Protocol

from skillcap.format import ParsedSkill

logger = logging.getLogger(__name__)

#: `SkillCallResult.reason` values; "" means an answer came back.
REASON_NO_MODEL = "no_model"
REASON_NO_VISION = "no_vision"
REASON_SKILLS_OFF = "skills_off"
REASON_SKILL_UNAVAILABLE = "skill_unavailable"
REASON_NOTE_NOT_VISIBLE = "note_not_visible"
REASON_NO_ATTACHMENT = "no_attachment"
REASON_NOT_AN_IMAGE = "not_an_image"
REASON_TOO_LARGE = "too_large"
REASON_READ_FAILED = "read_failed"
REASON_NO_INPUT = "no_input"

#: Input cap of `run_on_text` and its hard ceiling.
DEFAULT_MAX_TEXT_CHARS = 4000
MAX_TEXT_CHARS_CEILING = 20000

#: `ChatOutcome.reason` values of `ChatFn`; "" means an answer came back.
CHAT_TIMEOUT = "timeout"
CHAT_ERROR = "model_error"
CHAT_EMPTY = "no_answer"


@dataclass(frozen=True)
class ChatOutcome:
    """Result of `ChatFn`: the stripped answer text, or why there is none."""

    text: str
    reason: str = ""  # "" | CHAT_TIMEOUT | CHAT_ERROR | CHAT_EMPTY
    detail: str = ""  # "<ExcType>: <message>" for CHAT_TIMEOUT / CHAT_ERROR


@dataclass(frozen=True)
class SkillProvenance:
    """Where a successful skill answer came from: the skill note, its bytes,
    the model, and the attachment it looked at."""

    skill_name: str
    skill_note_id: str
    sha256: str
    model_id: str
    attachment_id: str | None = None
    max_text_chars: int | None = None


@dataclass(frozen=True)
class SkillCallResult:
    """Outcome of `run_on_image` or `run_on_text`: the framed answer and its
    provenance on success, a message and a reason constant on failure."""

    answer: str | None
    failure: str = ""
    reason: str = ""
    provenance: SkillProvenance | None = None


def skill_text_prompt(skill_text: str, text: str, focus: str = "") -> str:
    """The text of the one model call `run_on_text` makes: *skill_text*,
    the apply line, the optional *focus*, and the input *text*. Public so a
    harness sends the model exactly what a run sends; the input cut is
    applied by the caller, not here."""
    prompt = skill_text + "\n\nApply the skill above to the text below."
    if focus:
        prompt += f"\n\nFocus: {focus}"
    return prompt + "\n\nText:\n" + text


class ChatFn(Protocol):
    """One model call: *text* plus an optional image, bounded by *timeout_s*.
    Never raises by contract: the host's adapter maps a timeout or any
    exception to a `ChatOutcome` whose `reason` says which."""

    async def __call__(
        self, text: str, image: bytes | None, image_mime: str | None, timeout_s: float
    ) -> ChatOutcome: ...


@dataclass(frozen=True)
class ImageInput:
    """The image bytes `run_on_image` sends, with what the host read them from."""

    data: bytes
    mime: str
    attachment_id: str
    filename: str


@dataclass(frozen=True)
class RunMessages:
    """Every refusal and failure message of a run; the host passes its own."""

    no_model_text: str = "No language model is available for this skill call."
    no_model_image: str = "No language model is available to look at the image."
    no_vision: str = "The language model cannot read images."
    skill_unavailable: str = "Skill '{skill}' is not available."
    skill_empty: str = "Skill '{skill}' has no content to run."
    no_input: str = "There is no text to apply the skill to."
    text_failed: str = "The skill '{skill}' could not be applied to the text ({error})."
    text_no_answer: str = "The model returned no answer for the skill '{skill}'."
    image_failed: str = "Could not analyze the image '{filename}' ({error})."
    image_no_answer: str = "The model returned no answer for the image '{filename}'."
    image_too_large: str = (
        "The image '{filename}' is {size} bytes; the limit is {limit}."
    )


class SkillRunner[S: ParsedSkill]:
    """Applies one skill to a text or an image in ONE model call, through the
    hooks the host injects; mirrors the check order of the host's capture-side
    runners so nothing expensive runs before its precondition."""

    def __init__(
        self,
        *,
        load_skill: Callable[[Any, str], S | None],
        skill_text: Callable[[S], str],
        skill_question: Callable[[S, str, bool], str],
        provenance: Callable[[S], tuple[str, str]],
        unavailable: Callable[[], str | None] = lambda: None,
        frame_answer: Callable[[str, str], str] = lambda name, text: text,
        messages: RunMessages = RunMessages(),
        image_max_bytes: int | None = None,
    ) -> None:
        self._load_skill = load_skill
        self._skill_text = skill_text
        self._skill_question = skill_question
        self._provenance = provenance
        self._unavailable = unavailable
        self._frame_answer = frame_answer
        self._messages = messages
        self._image_max_bytes = image_max_bytes

    async def run_on_text(
        self,
        context: Any,
        *,
        chat: ChatFn | None,
        model_id: str,
        skill: str,
        text: str,
        focus: str = "",
        max_text_chars: int = DEFAULT_MAX_TEXT_CHARS,
        timeout_s: float,
    ) -> SkillCallResult:
        """Apply *skill* to *text* in ONE tool-free text call. Ordered so
        nothing expensive runs before its precondition: the model, the
        availability hook, the skill, the input, then the model. Never
        raises. *focus* is used as given: the caller sanitises it."""
        if chat is None:
            return SkillCallResult(None, self._messages.no_model_text, REASON_NO_MODEL)

        reason = self._unavailable()
        if reason is not None:
            return SkillCallResult(None, reason, REASON_SKILLS_OFF)

        loaded = self._load_skill(context, skill)
        if loaded is None or loaded.name != skill:
            return SkillCallResult(
                None,
                self._messages.skill_unavailable.format(skill=skill[:80]),
                REASON_SKILL_UNAVAILABLE,
            )
        text_body = self._skill_text(loaded)
        if not text_body:
            return SkillCallResult(
                None,
                self._messages.skill_empty.format(skill=skill[:80]),
                REASON_SKILL_UNAVAILABLE,
            )

        if not text.strip():
            return SkillCallResult(None, self._messages.no_input, REASON_NO_INPUT)

        cap = min(max(max_text_chars, 1), MAX_TEXT_CHARS_CEILING)
        outcome: ChatOutcome = await chat(
            skill_text_prompt(text_body, text.strip()[:cap], focus),
            None,
            None,
            timeout_s,
        )
        if outcome.reason in (CHAT_TIMEOUT, CHAT_ERROR):
            return SkillCallResult(
                None,
                self._messages.text_failed.format(
                    skill=loaded.name, error=outcome.detail
                ),
                outcome.reason,
            )
        if outcome.reason == CHAT_EMPTY:
            return SkillCallResult(
                None,
                self._messages.text_no_answer.format(skill=loaded.name),
                CHAT_EMPTY,
            )
        note_id, sha256 = self._provenance(loaded)
        logger.info(
            "skill_run skill=%s note=%s sha256=%s model=%s answer_chars=%d",
            loaded.name,
            note_id,
            sha256,
            model_id,
            len(outcome.text),
        )
        return SkillCallResult(
            self._frame_answer(loaded.name, outcome.text),
            "",
            "",
            SkillProvenance(
                skill_name=loaded.name,
                skill_note_id=note_id,
                sha256=sha256,
                model_id=model_id,
                attachment_id=None,
                max_text_chars=cap,
            ),
        )

    async def run_on_image(
        self,
        context: Any,
        *,
        chat: ChatFn | None,
        supports_vision: bool,
        model_id: str,
        skill: str,
        fetch_image: Callable[[], Awaitable[ImageInput | SkillCallResult]],
        focus: str = "",
        timeout_s: float,
        ask_region: bool = False,
    ) -> SkillCallResult:
        """Apply *skill* to one image in ONE vision call. Ordered so nothing
        expensive runs before its precondition: the model flags, the
        availability hook, the skill, the question, then *fetch_image* (the
        host checks visibility, mime and size there and may return a failure
        result itself), the byte cap, then the model. Never raises. *focus*
        is used as given: the caller sanitises it."""
        if chat is None:
            return SkillCallResult(None, self._messages.no_model_image, REASON_NO_MODEL)
        if not supports_vision:
            return SkillCallResult(None, self._messages.no_vision, REASON_NO_VISION)

        reason = self._unavailable()
        if reason is not None:
            return SkillCallResult(None, reason, REASON_SKILLS_OFF)

        loaded = self._load_skill(context, skill)
        if loaded is None or loaded.name != skill:
            return SkillCallResult(
                None,
                self._messages.skill_unavailable.format(skill=skill[:80]),
                REASON_SKILL_UNAVAILABLE,
            )
        question = self._skill_question(loaded, focus, ask_region)
        if not question:
            return SkillCallResult(
                None,
                self._messages.skill_empty.format(skill=skill[:80]),
                REASON_SKILL_UNAVAILABLE,
            )

        fetched = await fetch_image()
        if isinstance(fetched, SkillCallResult):
            return fetched
        if (
            self._image_max_bytes is not None
            and len(fetched.data) > self._image_max_bytes
        ):
            return SkillCallResult(
                None,
                self._messages.image_too_large.format(
                    filename=fetched.filename,
                    size=len(fetched.data),
                    limit=self._image_max_bytes,
                ),
                REASON_TOO_LARGE,
            )

        outcome: ChatOutcome = await chat(
            question, fetched.data, fetched.mime, timeout_s
        )
        if outcome.reason in (CHAT_TIMEOUT, CHAT_ERROR):
            return SkillCallResult(
                None,
                self._messages.image_failed.format(
                    filename=fetched.filename, error=outcome.detail
                ),
                outcome.reason,
            )
        if outcome.reason == CHAT_EMPTY:
            return SkillCallResult(
                None,
                self._messages.image_no_answer.format(filename=fetched.filename),
                CHAT_EMPTY,
            )
        note_id, sha256 = self._provenance(loaded)
        logger.info(
            "skill_run skill=%s note=%s sha256=%s attachment=%s model=%s answer_chars=%d",
            loaded.name,
            note_id,
            sha256,
            fetched.attachment_id,
            model_id,
            len(outcome.text),
        )
        return SkillCallResult(
            self._frame_answer(loaded.name, outcome.text),
            "",
            "",
            SkillProvenance(
                skill_name=loaded.name,
                skill_note_id=note_id,
                sha256=sha256,
                model_id=model_id,
                attachment_id=fetched.attachment_id,
            ),
        )
