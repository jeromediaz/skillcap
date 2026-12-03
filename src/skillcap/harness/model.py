"""An OpenAI-compatible chat completion client using only the standard
library, for talking to a local model server."""

from __future__ import annotations

import base64
import json
import os
import re
import time
import urllib.request
from dataclasses import dataclass
from typing import Any

DEFAULT_BASE_URL = "http://localhost:11234/v1"
_THINK = re.compile(r"<think>.*?</think>", re.S)


@dataclass(frozen=True)
class Reply:
    text: str
    latency_s: float
    prompt_tokens: int | None
    completion_tokens: int | None
    tool_calls: tuple[str, ...] = ()


def base_url(explicit: str | None = None) -> str:
    return (
        explicit or os.environ.get("SKILLCAP_LLM_BASE_URL") or DEFAULT_BASE_URL
    ).rstrip("/")


def discover_model(url: str) -> str:
    """The model the server has loaded (the first one it lists otherwise).
    Raises ``RuntimeError`` with a clear message when the server is down."""
    try:
        # Dev CLI: the base URL is an operator flag/env, default localhost
        # (Aikido #1010606447).
        with urllib.request.urlopen(f"{url}/models", timeout=10) as response:
            payload = json.load(response)
    except OSError as exc:
        raise RuntimeError(f"no LLM server at {url}: {exc}") from exc
    models = payload.get("data") or []
    loaded = [m for m in models if m.get("loaded")] or models
    if not loaded:
        raise RuntimeError(f"the LLM server at {url} lists no model")
    return str(loaded[0]["id"])


def build_messages(
    *,
    user_text: str,
    system: str | None = None,
    image: bytes | None = None,
    image_mime: str = "image/png",
) -> list[dict[str, Any]]:
    """The chat messages: an optional system prompt, then one user turn whose
    content is the text, followed by the image when there is one."""
    messages: list[dict[str, Any]] = []
    if system:
        messages.append({"role": "system", "content": system})
    if image is None:
        messages.append({"role": "user", "content": user_text})
        return messages
    encoded = base64.b64encode(image).decode()
    messages.append(
        {
            "role": "user",
            "content": [
                {"type": "text", "text": user_text},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{image_mime};base64,{encoded}"},
                },
            ],
        }
    )
    return messages


def chat(
    url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
    timeout_s: float = 600,
    tools: list[dict[str, Any]] | None = None,
) -> Reply:
    """One chat completion. *temperature* and *max_tokens* are sent only when
    given, so the server's own defaults (what a production run gets) apply
    otherwise. *tools* is an OpenAI tool array; with it the request asks for
    ``tool_choice: "auto"``. A ``<think>`` block is dropped from the text."""
    body: dict[str, Any] = {"model": model, "messages": messages}
    if temperature is not None:
        body["temperature"] = temperature
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    if tools is not None:
        body["tools"] = tools
        body["tool_choice"] = "auto"
    request = urllib.request.Request(
        f"{url}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.monotonic()
    # Dev CLI: *url* is the same operator-controlled base URL as in
    # discover_model (Aikido #1010606450).
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        payload = json.load(response)
    latency = time.monotonic() - started
    content = payload["choices"][0]["message"].get("content") or ""
    calls = payload["choices"][0]["message"].get("tool_calls") or []
    usage = payload.get("usage") or {}
    return Reply(
        text=_THINK.sub("", content).strip(),
        latency_s=round(latency, 1),
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        tool_calls=tuple(str(c.get("function", {}).get("name", "")) for c in calls),
    )
