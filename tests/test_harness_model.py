"""The harness model client: base-URL resolution and the message shape."""

from __future__ import annotations

import io
import json
from typing import Any

import pytest

from skillcap.harness import model
from skillcap.harness.model import DEFAULT_BASE_URL, base_url, build_messages


def test_chat_drops_the_think_block_and_reads_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = {
        "choices": [
            {
                "message": {
                    "content": "<think>plan\nmore</think>\n1. finding",
                    "tool_calls": [{"function": {"name": "lint"}}],
                }
            }
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 3},
    }

    def fake_urlopen(request: Any, timeout: float) -> io.BytesIO:
        return io.BytesIO(json.dumps(payload).encode())

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    reply = model.chat("http://llm", "m", [{"role": "user", "content": "hi"}])
    assert reply.text == "1. finding"
    assert (reply.prompt_tokens, reply.completion_tokens) == (12, 3)
    assert reply.tool_calls == ("lint",)


def test_base_url_uses_the_env_var_without_a_trailing_slash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SKILLCAP_LLM_BASE_URL", "http://srv:1/v1/")
    assert base_url() == "http://srv:1/v1"


def test_explicit_base_url_wins_over_the_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SKILLCAP_LLM_BASE_URL", "http://srv:1/v1")
    assert base_url("http://other:2/v1/") == "http://other:2/v1"


def test_base_url_defaults_when_nothing_is_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SKILLCAP_LLM_BASE_URL", raising=False)
    assert base_url() == DEFAULT_BASE_URL


def test_build_messages_without_an_image() -> None:
    assert build_messages(user_text="hi") == [{"role": "user", "content": "hi"}]
    assert build_messages(user_text="hi", system="sys") == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
    ]


def test_build_messages_with_an_image() -> None:
    (message,) = build_messages(user_text="hi", image=b"png", image_mime="image/png")
    assert message["role"] == "user"
    text, image = message["content"]
    assert text == {"type": "text", "text": "hi"}
    # base64 of b"png"
    assert image == {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64,cG5n"},
    }
