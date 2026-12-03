from typing import Any

import pytest

from skillcap.frontmatter import parse_frontmatter


def test_no_block_returns_text_unchanged() -> None:
    text = "Just a plain note.\n"
    assert parse_frontmatter(text) == ({}, text)


def test_invalid_yaml_returns_text_unchanged() -> None:
    text = "---\ntitle: [unterminated\n---\nBody.\n"
    assert parse_frontmatter(text) == ({}, text)


def test_non_mapping_block_is_stripped_as_empty_frontmatter() -> None:
    text = "---\n- a\n---\nBody.\n"
    assert parse_frontmatter(text) == ({}, "Body.\n")


def test_python_tag_is_rejected_not_executed(monkeypatch: pytest.MonkeyPatch) -> None:
    def _explode(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("os.system must never run")

    monkeypatch.setattr("os.system", _explode)
    text = '---\nrun: !!python/object/apply:os.system ["echo hi"]\n---\nBody.\n'
    assert parse_frontmatter(text) == ({}, text)
