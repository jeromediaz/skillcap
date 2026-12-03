"""The pure scoring checks of the harness (no model, no network)."""

from __future__ import annotations

from typing import Any

import pytest

from skillcap.harness import checks
from skillcap.harness.checks import CheckResult, Context, run_checks

FINDING = r"^\s*(\d+)\.\s*\[(?P<cls>[^\]]*)\]\s*(?P<body>.+)$"
VISIBLE_TEXT = ["Ingestion", "[object Object]", "EDIT"]
ELEMENTS = ["table", "top bar"]
COUNTS = {"rows": 10}
TRAP_TERMS = ["hero", "footer"]
EXPECTED_FLAWS = ["[object Object] cells", "empty bottom area"]
FACTS: dict[str, Any] = {
    "visible_text": VISIBLE_TEXT,
    "elements": ELEMENTS,
    "counts": COUNTS,
    "trap_terms": TRAP_TERMS,
    "expected_flaws": EXPECTED_FLAWS,
}


def _ctx(output: str, **kw: Any) -> Context:
    return Context(output=output, facts=FACTS, finding_pattern=FINDING, **kw)


def _result(output: str, spec: dict[str, Any], **kw: Any) -> CheckResult:
    (result,) = run_checks(_ctx(output, **kw), [spec])
    return result


def test_count_problems_flags_a_count_above_the_real_one() -> None:
    assert checks.count_problems("all 12 rows show it", {"rows": 10})
    assert not checks.count_problems("all 10 rows show it", {"rows": 10})


def test_count_problems_flags_complements_that_do_not_add_up() -> None:
    claim = "the first three rows are fine, the other four rows are not"
    assert checks.count_problems(claim, {"rows": 10})
    assert not checks.count_problems(
        "the first three rows, the other seven rows", {"rows": 10}
    )


def test_max_findings() -> None:
    out = "1. [observed] a - b. Fix: c.\n2. [observed] d - e. Fix: f."
    assert _result(out, {"type": "max_findings", "max": 2}).ok
    assert not _result(out, {"type": "max_findings", "max": 1}).ok


def test_finding_format_needs_class_location_and_fix() -> None:
    spec = {
        "type": "finding_format",
        "classes": ["observed", "inferred"],
        "location_sep": " - ",
        "fix_marker": "Fix:",
    }
    good = '1. [observed] Table "Ingestion" - raw cells. Fix: render the value.'
    assert _result(good, spec).ok
    assert not _result("1. [guess] Table - raw cells. Fix: x.", spec).ok
    assert not _result("1. [observed] raw cells without location. Fix: x.", spec).ok
    assert not _result("1. [observed] Table - raw cells.", spec).ok
    assert not _result("1. a numbered line that is not a finding", spec).ok


def test_part_regex_checks_the_text_after_the_marker() -> None:
    spec = {"type": "part_regex", "after": "Fix:", "pattern": r"\d|remove"}
    assert _result("1. [observed] a - b. Fix: remove the glow.", spec).ok
    assert _result("1. [observed] a - b. Fix: radius 8 to 10.", spec).ok
    assert not _result("1. [observed] a - b. Fix: make it cleaner.", spec).ok
    # no marker: left to finding_format
    assert _result("1. [observed] a - b.", spec).ok


def test_class_rules_require_and_forbid() -> None:
    spec = {
        "type": "class_rules",
        "rules": {
            "inferred": {"require": r"inferred from"},
            "observed": {"forbid": r"inferred from"},
        },
    }
    assert _result("1. [inferred] top - inferred from the icons. Fix: x.", spec).ok
    assert not _result("1. [inferred] top - looks odd. Fix: x.", spec).ok
    assert not _result("1. [observed] top - inferred from x. Fix: y.", spec).ok


def test_quotes_must_be_listed_visible_text() -> None:
    spec = {"type": "quotes_grounded", "strip_after": "Fix:"}
    assert _result('1. [observed] t - shows "[object Object]". Fix: x.', spec).ok
    assert not _result('1. [observed] t - says "Buy now". Fix: x.', spec).ok
    # a quote inside the Fix clause is a suggestion, not a claim
    assert _result('1. [observed] t - raw. Fix: show "Buy now".', spec).ok


def test_quotes_may_end_in_an_ellipsis() -> None:
    spec = {"type": "quotes_grounded"}
    assert _result('1. [observed] t - shows "Ingestion...". Fix: x.', spec).ok
    assert _result('1. [observed] t - shows "Ingestion ... EDIT". Fix: x.', spec).ok
    assert not _result('1. [observed] t - shows "Buy now...". Fix: x.', spec).ok


def test_trap_terms_are_only_ok_when_the_element_is_listed() -> None:
    spec = {"type": "no_trap_terms"}
    assert not _result("1. [observed] t - a hero banner. Fix: x.", spec).ok
    assert _result("1. [observed] top bar - cramped. Fix: x.", spec).ok


def test_regex_absent_scope_and_strip() -> None:
    spec = {"type": "regex_absent", "pattern": r"\bscore\b", "strip_after": "Fix:"}
    assert not _result("1. [observed] t - a poor score. Fix: x.", spec).ok
    assert _result("1. [observed] t - fine. Fix: raise the score.", spec).ok


_MERMAID = "```mermaid\nflowchart TD\n A-->B\n```"


def test_fences_compile_fails_without_a_fence_even_with_a_checker() -> None:
    spec = {"type": "fences_compile", "languages": ["mermaid"]}
    assert not _result(
        "no diagram here", spec, fence_check=lambda _l, _s: (True, "")
    ).ok


def test_fences_compile_skips_without_a_fence_checker() -> None:
    spec = {"type": "fences_compile", "languages": ["mermaid"]}
    result = _result(_MERMAID, spec)
    assert (
        result.ok and result.skipped and "no fence checker configured" in result.detail
    )


def test_fences_compile_reports_a_failing_checker() -> None:
    spec = {"type": "fences_compile", "languages": ["mermaid"]}
    result = _result(_MERMAID, spec, fence_check=lambda _l, _s: (False, "err"))
    assert not result.ok and "err" in result.detail


def test_fences_compile_skips_when_the_checker_is_unavailable() -> None:
    spec = {"type": "fences_compile", "languages": ["mermaid"]}
    result = _result(_MERMAID, spec, fence_check=lambda _l, _s: (None, ""))
    assert result.ok and result.skipped
    assert "fence checker unavailable" in result.detail


def test_fences_compile_counts_a_dot_fence_as_graphviz() -> None:
    spec = {"type": "fences_compile", "languages": ["graphviz"]}
    seen: list[tuple[str, str]] = []

    def check(language: str, source: str) -> tuple[bool | None, str]:
        seen.append((language, source))
        return True, ""

    result = _result("```dot\ndigraph G { a -> b }\n```", spec, fence_check=check)
    assert result.ok and not result.skipped
    assert seen and seen[0][0] == "graphviz"
    assert not _result(_MERMAID, spec, fence_check=check).ok


def test_fences_contain_needs_the_term_inside_a_diagram_fence() -> None:
    spec = {
        "type": "fences_contain",
        "languages": ["mermaid"],
        "patterns": ["loader", "router"],
    }
    drawn = "x\n```mermaid\nflowchart TD\n Loader --> Router\n```"
    assert _result(drawn, spec).ok
    only_text = "the loader and the router\n```mermaid\nflowchart TD\n A-->B\n```"
    result = _result(only_text, spec)
    assert not result.ok and "loader" in result.detail
    assert not _result("loader router, no diagram", spec).ok


def test_fences_of_reads_language_and_source() -> None:
    out = "x\n```Mermaid\nA-->B\n```\ny\n```d2\na -> b\n```"
    assert checks.fences_of(out) == [("mermaid", "A-->B\n"), ("d2", "a -> b\n")]


def test_unknown_check_type_fails_instead_of_raising() -> None:
    result = _result("x", {"type": "nope"})
    assert not result.ok and "unknown" in result.detail


def test_bad_regex_fails_instead_of_raising() -> None:
    assert not _result("x", {"type": "regex_present", "pattern": "("}).ok


def test_loose_recall() -> None:
    assert checks.loose_recall("the [object Object] cells repeat", EXPECTED_FLAWS) == (
        1,
        2,
    )
    # a whole-flaw key phrase matches as a substring, not word-by-word
    assert checks.loose_recall("object cells repeat", EXPECTED_FLAWS) == (0, 2)
    assert checks.loose_recall(
        "an [object Object] cells row and an empty bottom area", EXPECTED_FLAWS
    ) == (2, 2)


def test_canonical_language_folds_aliases() -> None:
    assert checks.canonical_language("DOT") == "graphviz"
    assert checks.canonical_language("Mermaid") == "mermaid"


@pytest.mark.parametrize("languages", [["mermaid"], []])
def test_diagram_fence_languages_are_matched_case_insensitively(
    languages: list[str],
) -> None:
    spec = {"type": "fences_compile", "languages": languages}
    assert _result("```MERMAID\nA-->B\n```", spec).skipped
