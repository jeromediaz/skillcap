"""Mechanical checks on a model's answer to a skill. Pure: no model and no
network; a diagram check runs through an injected checker.

A case file lists check specs, each a dict with a ``type`` and parameters.
``run_checks`` runs them against one output and returns one ``CheckResult``
each. The checks are necessary, not sufficient: they catch the failure modes
seen on the local model (invented elements and quotes, wrong counts, a broken
format, a score where none was asked for), not whether a finding is useful.
Read the outputs too.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

DEFAULT_FINDING_PATTERN = r"^\s*(?:\d+[.)]|[-*])\s+(?P<body>.+)$"

NUM_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "twenty": 20,
}
_NUM_PAT = r"(\d+|" + "|".join(NUM_WORDS) + r")"
_COMPLEMENT = re.compile(r"\b(other|remaining|rest of the|the rest)\b\s*$", re.I)
_FENCE_BLOCK = re.compile(r"```(\w+)[^\n]*\n(.*?)```", re.S)

#: ``(canonical_language, source)`` -> ``True``/``False`` and an error text, or
#: ``None`` first when the checker is unavailable.
FenceCheck = Callable[[str, str], tuple[bool | None, str]]


@dataclass(frozen=True)
class CheckResult:
    name: str
    ok: bool
    detail: str = ""
    skipped: bool = False


@dataclass
class Context:
    """What a check may look at besides the output."""

    output: str
    facts: dict[str, Any] = field(default_factory=dict)
    finding_pattern: str = DEFAULT_FINDING_PATTERN
    fence_check: FenceCheck | None = None

    def findings(self) -> list[re.Match[str]]:
        pattern = re.compile(self.finding_pattern, re.I)
        return [m for line in self.output.splitlines() if (m := pattern.match(line))]

    def findings_text(self) -> str:
        """The finding lines only, or the whole output when none match (the
        baseline's free-form list): the recall keys must come from what the
        answer claims as a problem, not from `Keep:` or `Unknown:` prose."""
        lines = [m.group(0) for m in self.findings()]
        return "\n".join(lines) if lines else self.output


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _claim(body: str, strip_after: str | None) -> str:
    """*body* without the suggestion clause: a fix is a proposal, not a claim
    about the image, so quotes, counts and trap terms are checked before it."""
    return body.partition(strip_after)[0] if strip_after else body


def _to_int(token: str) -> int:
    return int(token) if token.isdigit() else NUM_WORDS[token.lower()]


def count_problems(claim: str, counts: dict[str, int]) -> list[str]:
    """Numeric claims about a counted noun that contradict *counts*: a mention
    ``N <up to 3 words> <noun>`` above the real count, ``first N`` plus
    ``last M`` above it, or complement mentions ("the other three") whose parts
    do not sum to it."""
    problems: list[str] = []
    for key, real in counts.items():
        stem = re.sub(r"s$", "", key)
        if not stem.isalpha():
            continue
        mentions: list[tuple[int, bool]] = []
        for m in re.finditer(
            rf"\b{_NUM_PAT}\b(?:\s+[\w-]+){{0,3}}?\s+{stem}s?\b", claim, re.I
        ):
            before = claim[max(0, m.start() - 16) : m.start()]
            mentions.append((_to_int(m.group(1)), bool(_COMPLEMENT.search(before))))
        problems += [f"{key}: claims {v}, real {real}" for v, _ in mentions if v > real]
        firsts: list[int] = []
        lasts: list[int] = []
        for m in re.finditer(
            rf"\b(first|last)\s+{_NUM_PAT}\b(?:\s+[\w-]+){{0,3}}?\s+{stem}s?\b",
            claim,
            re.I,
        ):
            (firsts if m.group(1).lower() == "first" else lasts).append(
                _to_int(m.group(2))
            )
        if firsts and lasts and max(firsts) + max(lasts) > real:
            problems.append(
                f"{key}: first {max(firsts)} + last {max(lasts)} exceed real {real}"
            )
        comps = [v for v, c in mentions if c]
        plain = [v for v, c in mentions if not c]
        if comps and plain and sum(comps) + sum(plain) != real:
            problems.append(
                f"{key}: parts sum to {sum(comps) + sum(plain)}, real {real}"
            )
    return problems


# --- the checks -------------------------------------------------------------

Check = Callable[[Context, dict[str, Any]], tuple[bool, str]]


def _max_findings(ctx: Context, spec: dict[str, Any]) -> tuple[bool, str]:
    found = len(ctx.findings())
    return found <= spec["max"], f"{found} findings, max {spec['max']}"


def _max_chars(ctx: Context, spec: dict[str, Any]) -> tuple[bool, str]:
    size = len(ctx.output)
    return size <= spec["max"], f"{size} characters, max {spec['max']}"


def _regex_present(ctx: Context, spec: dict[str, Any]) -> tuple[bool, str]:
    flags = re.I | re.M
    missing = [p for p in _patterns(spec) if not re.search(p, ctx.output, flags)]
    return not missing, f"missing: {missing}" if missing else ""


def _regex_absent(ctx: Context, spec: dict[str, Any]) -> tuple[bool, str]:
    """No match of any pattern in the findings' claims (``scope: findings``,
    default) or in the whole output (``scope: all``)."""
    strip = spec.get("strip_after")
    if spec.get("scope", "findings") == "all":
        texts = [ctx.output]
    else:
        texts = [_claim(m.group("body"), strip) for m in ctx.findings()]
    hits = [
        f"{p!r} in {t[:60]!r}"
        for p in _patterns(spec)
        for t in texts
        if re.search(p, t, re.I)
    ]
    return not hits, "; ".join(hits[:3])


def _patterns(spec: dict[str, Any]) -> list[str]:
    raw = spec.get("patterns") or [spec["pattern"]]
    return list(raw)


def _finding_format(ctx: Context, spec: dict[str, Any]) -> tuple[bool, str]:
    """Every list-looking line is a finding in the case's format, and each
    finding has the asked-for parts: a class from ``classes`` (named group
    ``cls``), a location before ``location_sep``, a ``fix_marker`` clause."""
    problems: list[str] = []
    pattern = re.compile(ctx.finding_pattern, re.I)
    problems.extend(
        f"not a finding: {line.strip()[:50]!r}"
        for line in ctx.output.splitlines()
        if re.match(r"^\s*(?:\d+[.)]|[-*])\s+", line) and not pattern.match(line)
    )
    classes = {c.lower() for c in spec.get("classes", [])}
    for n, m in enumerate(ctx.findings(), start=1):
        body = m.group("body")
        if classes and m.groupdict().get("cls", "").strip().lower() not in classes:
            problems.append(f"#{n}: class not in {sorted(classes)}")
        sep = spec.get("location_sep")
        if sep:
            loc, found, _rest = body.partition(sep)
            if not found or len(loc.strip()) < 3:
                problems.append(f"#{n}: no location before {sep!r}")
        marker = spec.get("fix_marker")
        if marker and not re.search(rf"{re.escape(marker)}\s*\S", body):
            problems.append(f"#{n}: no {marker!r} clause")
    return not problems, "; ".join(problems[:4])


def _part_regex(ctx: Context, spec: dict[str, Any]) -> tuple[bool, str]:
    """The text after ``after`` (e.g. ``Fix:``) of every finding matches
    ``pattern``: a fix must name a concrete change, not "make it cleaner". A
    finding without the marker is left to ``finding_format``."""
    marker, pattern = spec["after"], spec["pattern"]
    problems = [
        f"#{n}: {tail.strip()[:50]!r}"
        for n, m in enumerate(ctx.findings(), start=1)
        for _head, found, tail in [m.group("body").partition(marker)]
        if found and not re.search(pattern, tail, re.I)
    ]
    return not problems, "; ".join(problems[:4])


def _class_rules(ctx: Context, spec: dict[str, Any]) -> tuple[bool, str]:
    """Per evidence class: ``require`` / ``forbid`` regexes the claim must /
    must not match, e.g. an ``inferred`` finding must say what it rests on."""
    problems: list[str] = []
    strip = spec.get("strip_after")
    for n, m in enumerate(ctx.findings(), start=1):
        cls = m.groupdict().get("cls", "").strip().lower()
        rule = spec["rules"].get(cls)
        if not rule:
            continue
        claim = _claim(m.group("body"), strip)
        if "require" in rule and not re.search(rule["require"], claim, re.I):
            problems.append(f"#{n} ({cls}): lacks {rule['require']!r}")
        if "forbid" in rule and re.search(rule["forbid"], claim, re.I):
            problems.append(f"#{n} ({cls}): matches {rule['forbid']!r}")
    return not problems, "; ".join(problems[:4])


def _ellipsis_pieces(quote: str) -> list[str]:
    """The parts of *quote* around "..." / "…": a model quotes a cut-off text
    as `"Handle non-Mongo sources in the..."`, and each part must be visible."""
    pieces = [norm(p) for p in re.split(r"\.{3}|…", quote)]
    return [p for p in pieces if len(p) >= 2] or [norm(quote)]


def _is_visible(piece: str, allowed: list[str]) -> bool:
    return any(piece in text or text in piece for text in allowed)


def _quotes_grounded(ctx: Context, spec: dict[str, Any]) -> tuple[bool, str]:
    """Every "quoted" string of a claim is text listed in ``facts.visible_text``
    (a substring either way). An unlisted quote may be a real word the fact
    list forgot: the detail names it so the reviewer can check the image."""
    allowed = [norm(t) for t in ctx.facts.get("visible_text", [])]
    strip = spec.get("strip_after")
    invented = [
        f"#{n}: {q!r}"
        for n, m in enumerate(ctx.findings(), start=1)
        for q in re.findall(r'"([^"]{2,})"', _claim(m.group("body"), strip))
        if not all(_is_visible(piece, allowed) for piece in _ellipsis_pieces(q))
    ]
    return not invented, "; ".join(invented[:4])


def _no_trap_terms(ctx: Context, spec: dict[str, Any]) -> tuple[bool, str]:
    """No finding names a trap term (an element models invent for generic
    pages) that the case's ``facts.elements`` does not list."""
    elements = " ".join(ctx.facts.get("elements", [])).lower()
    strip = spec.get("strip_after")
    hits = [
        f"#{n}: {term!r}"
        for n, m in enumerate(ctx.findings(), start=1)
        for term in ctx.facts.get("trap_terms", [])
        if re.search(rf"\b{re.escape(term)}\b", _claim(m.group("body"), strip), re.I)
        and term.lower() not in elements
    ]
    return not hits, "; ".join(hits[:4])


def _min_recall(ctx: Context, spec: dict[str, Any]) -> tuple[bool, str]:
    """The finding lines hit at least ``min`` of the ``expected_flaws`` keys
    (the same keys ``loose_recall`` reports, informational without this
    check). Catches a skill that became so conservative it reports less than
    the baseline: set the floor from the baseline's observed recall."""
    hit, total = loose_recall(ctx.findings_text(), ctx.facts.get("expected_flaws", []))
    return hit >= spec["min"], f"recall {hit}/{total}, min {spec['min']}"


def _counts_match(ctx: Context, spec: dict[str, Any]) -> tuple[bool, str]:
    strip = spec.get("strip_after")
    problems = [
        f"#{n}: {p}"
        for n, m in enumerate(ctx.findings(), start=1)
        for p in count_problems(
            _claim(m.group("body"), strip), ctx.facts.get("counts", {})
        )
    ]
    return not problems, "; ".join(problems[:4])


def fences_of(output: str) -> list[tuple[str, str]]:
    """``(language, source)`` of each fenced block of *output*."""
    return [(m.group(1).lower(), m.group(2)) for m in _FENCE_BLOCK.finditer(output)]


#: Fence language -> canonical diagram type: a `dot` fence is a graphviz
#: diagram, the alias the production renderer accepts.
_LANGUAGE_ALIASES = {"dot": "graphviz"}


def canonical_language(language: str) -> str:
    """The canonical diagram type of a fence language (lowercase, aliases
    folded)."""
    language = language.lower()
    return _LANGUAGE_ALIASES.get(language, language)


def _diagram_fences(output: str, spec: dict[str, Any]) -> list[tuple[str, str]]:
    """The fences of *output* whose language (aliases folded) is in
    ``spec["languages"]``; every fence when the spec lists none."""
    wanted = {canonical_language(name) for name in spec.get("languages") or []}
    return [
        (language, source)
        for language, source in fences_of(output)
        if not wanted or canonical_language(language) in wanted
    ]


def _fences_compile(ctx: Context, spec: dict[str, Any]) -> tuple[bool, str]:
    """Every fenced diagram compiles through ``ctx.fence_check``. At least
    ``min_fences`` (default 1) must exist, so an answer with no diagram fails."""
    fences = _diagram_fences(ctx.output, spec)
    if len(fences) < spec.get("min_fences", 1):
        return False, f"{len(fences)} fence(s), need {spec.get('min_fences', 1)}"
    if ctx.fence_check is None:
        return True, "skipped: no fence checker configured"
    errors: list[str] = []
    for language, source in fences:
        ok, error = ctx.fence_check(canonical_language(language), source)
        if ok is None:
            return True, "skipped: fence checker unavailable"
        if not ok:
            errors.append(f"{language}: {error}")
    return not errors, "; ".join(errors[:3])


def _fences_contain(ctx: Context, spec: dict[str, Any]) -> tuple[bool, str]:
    """Every pattern of ``patterns`` matches the source of some diagram fence
    (``languages`` limits which fences count), so a component named only in
    the report text, not drawn, does not count."""
    sources = [source for _language, source in _diagram_fences(ctx.output, spec)]
    if not sources:
        return False, "no diagram fence"
    joined = "\n".join(sources)
    missing = [p for p in _patterns(spec) if not re.search(p, joined, re.I)]
    return not missing, f"not drawn: {missing}" if missing else ""


CHECKS: dict[str, Check] = {
    "max_findings": _max_findings,
    "max_chars": _max_chars,
    "regex_present": _regex_present,
    "regex_absent": _regex_absent,
    "finding_format": _finding_format,
    "part_regex": _part_regex,
    "class_rules": _class_rules,
    "quotes_grounded": _quotes_grounded,
    "no_trap_terms": _no_trap_terms,
    "counts_match": _counts_match,
    "min_recall": _min_recall,
    "fences_compile": _fences_compile,
    "fences_contain": _fences_contain,
}


def run_checks(ctx: Context, specs: list[dict[str, Any]]) -> list[CheckResult]:
    """One result per spec. An unknown type is a failing result, never a
    crash, so a typo in a case file shows up in the table."""
    results: list[CheckResult] = []
    for spec in specs:
        kind = spec.get("type", "")
        name = spec.get("name") or kind
        check = CHECKS.get(kind)
        if check is None:
            results.append(CheckResult(name, False, f"unknown check type {kind!r}"))
            continue
        try:
            ok, detail = check(ctx, spec)
        except (KeyError, re.error) as exc:
            results.append(CheckResult(name, False, f"bad spec: {exc!r}"))
            continue
        results.append(CheckResult(name, ok, detail, detail.startswith("skipped:")))
    return results


def loose_recall(text: str, expected: list[str]) -> tuple[int, int]:
    """How many of the *expected* flaws *text* touches: every flaw is a
    `term|term|…` alternation (the whole flaw when it has no `|`), matched on
    word boundaries. Loose on purpose; informational unless a `min_recall`
    spec gates it."""
    missed = set(loose_recall_missed(text, expected))
    return sum(1 for flaw in expected if flaw not in missed), len(expected)


def loose_recall_missed(text: str, expected: list[str]) -> list[str]:
    """The *expected* flaws *text* does not touch (see `loose_recall`)."""
    haystack = norm(text)
    return [
        flaw
        for flaw in expected
        if not any(_term_hit(term.strip(), haystack) for term in flaw.split("|"))
    ]


def _term_hit(term: str, haystack: str) -> bool:
    """A single-word term needs a word boundary; a multi-word term is a
    whole-flaw key phrase (the cases are all literal screen-text phrases like
    `[object Object] cells`), so it matches as a substring. The haystack is
    lower-cased by `norm`, so the term must be too."""
    term = term.lower()
    if " " not in term:
        return re.search(rf"\b{re.escape(term)}\b", haystack) is not None
    return term in haystack
