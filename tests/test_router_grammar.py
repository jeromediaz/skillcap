"""Data-driven grammar checks of the router read from a JSON fixture."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from skillcap.router import (
    RouterConfig,
    normalise,
    route_skill_command,
)

_FIXTURE = Path(__file__).parent / "fixtures" / "router_grammar.json"
_DATA: dict[str, Any] = json.loads(_FIXTURE.read_text(encoding="utf-8"))

_CONFIG = RouterConfig(
    image_mime_types=frozenset({"image/png", "image/jpeg"}),
    image_max_bytes=100,
    safe_filename=lambda name: (
        "".join(
            ch for ch in (name or "unnamed") if ch.isprintable() and ch not in '"\\[]'
        ).strip()[:120]
        or "unnamed"
    ),
    skill_line=lambda s, f, fo, n: f'[Skill] use {s} on {f} ({fo}) named "{n}"',
    notice_tool_unwired="unwired notice",
    notice_no_image="no image notice",
    notice_image_too_large="too large notice",
)


@pytest.mark.parametrize(
    "case",
    _DATA["fold"],
    ids=[case["input"].encode("unicode_escape").decode() for case in _DATA["fold"]],
)
def test_fold(case: dict[str, str]) -> None:
    assert normalise(case["input"]) == case["expected"]


@pytest.mark.parametrize(
    "case",
    _DATA["route"],
    ids=[case["message"].replace(" ", "-") for case in _DATA["route"]],
)
def test_route(case: dict[str, Any]) -> None:
    route = route_skill_command(
        case["message"],
        skill_names=lambda: case["skills"],
        current_files=[],
        tool_wired=True,
        vision=True,
        text_skills=lambda: case["skills"],
        config=_CONFIG,
    )
    assert route.kind == case["kind"]
    assert route.trigger == case["trigger"]
    assert (route.skill or None) == case["skill"]
