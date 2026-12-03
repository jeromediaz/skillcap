"""Parse an optional leading YAML front matter block."""

from __future__ import annotations

from re import DOTALL
from re import compile as re_compile
from typing import Any

import yaml

_FRONTMATTER_RE = re_compile(r"\A---\r?\n(.*?)\r?\n---\r?\n?", DOTALL)


def parse_frontmatter(raw_text: str) -> tuple[dict[str, Any], str]:
    """Parse an optional leading YAML frontmatter block (`---\\n...\\n---`).

    Returns `(frontmatter_dict, body_without_frontmatter)`. `frontmatter_dict`
    is `{}` if there is no frontmatter block, it fails to parse as YAML, or
    it doesn't parse to a mapping — in every such case the body is returned
    unchanged (frontmatter is optional and best-effort).
    """
    match = _FRONTMATTER_RE.match(raw_text)
    if not match:
        return {}, raw_text

    body = raw_text[match.end() :]
    try:
        data = yaml.safe_load(match.group(1))
    except yaml.YAMLError:
        return {}, raw_text

    if not isinstance(data, dict):
        return {}, body

    return data, body
