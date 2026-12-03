"""The generic run loop and reports (no model, no network)."""

from __future__ import annotations

import json
import pathlib
from typing import Any

from _pytest.capture import CaptureFixture

from skillcap.harness.model import Reply
from skillcap.harness.runner import (
    Arm,
    parse_arm,
    run_arms,
    score_output,
    summarize,
    write_reports,
)

PATTERN = r"^\s*(\d+)\.\s*\[(?P<cls>[^\]]*)\]\s*(?P<body>.+)$"


def test_parse_arm() -> None:
    assert parse_arm("none") == Arm("none", None)
    assert parse_arm("v2=a/b.md") == Arm("v2", pathlib.Path("a/b.md"))
    assert parse_arm("a/demo.md") == Arm("demo", pathlib.Path("a/demo.md"))


def test_score_output_merges_default_and_case_checks() -> None:
    case_file = {
        "finding_pattern": PATTERN,
        "checks": [{"type": "max_findings", "max": 1}],
    }
    case = {"id": "c", "checks": [{"type": "max_chars", "max": 5}]}
    out = "1. [observed] a - b. Fix: c.\n2. [observed] d - e. Fix: f."
    score = score_output(case_file, case, out, None)
    assert not score["pass"]
    assert [c["ok"] for c in score["checks"]] == [False, False]


def test_summarize_counts_failures_per_arm() -> None:
    def row(arm: str, ok: bool) -> dict[str, Any]:
        return {
            "arm": arm,
            "case": "c",
            "run": 1,
            "meta": {"latency_s": 10},
            "score": {
                "pass": ok,
                "n_findings": 2,
                "recall": [1, 2],
                "checks": [
                    {
                        "name": "no_invented_quote",
                        "ok": ok,
                        "detail": "",
                        "skipped": False,
                    }
                ],
            },
        }

    text = summarize([row("none", False), row("v2", True), row("v2", True)])
    assert "none: 0/1 runs" in text and "no_invented_quote x1" in text
    assert "v2: 2/2 runs" in text


def test_write_reports_writes_the_three_files(
    tmp_path: pathlib.Path, capsys: CaptureFixture[str]
) -> None:
    rows = [
        {
            "arm": "v2",
            "case": "c",
            "run": 1,
            "meta": {},
            "output": "text",
            "score": {"pass": True, "n_findings": 0, "recall": [0, 0], "checks": []},
        }
    ]
    write_reports(tmp_path, rows)
    assert json.loads((tmp_path / "results.json").read_text())[0]["arm"] == "v2"
    assert "## c / v2 / run 1 PASS" in (tmp_path / "review.md").read_text()
    assert (tmp_path / "summary.txt").exists()


def test_baseline_skips_skill_only_checks_and_reads_plain_lists() -> None:
    case_file = {
        "finding_pattern": PATTERN,
        "facts_defaults": {"trap_terms": ["hero"]},
        "checks": [
            {"type": "finding_format", "skill_only": True},
            {"type": "no_trap_terms"},
        ],
    }
    out = "1. A hero banner dominates the page."  # no [class]: a plain list
    skill_arm = score_output(case_file, {"id": "c"}, out, None)
    baseline = score_output(case_file, {"id": "c"}, out, None, baseline=True)
    assert [c["name"] for c in baseline["checks"]] == ["no_trap_terms"]
    assert baseline["n_findings"] == 1 and not baseline["pass"]  # trap term caught
    assert skill_arm["n_findings"] == 0  # not in the skill's format


def _stub_build_request(
    case_file: dict[str, Any], case: dict[str, Any], skill: Any
) -> tuple[list[dict[str, Any]], str]:
    return ([{"role": "user", "content": "q"}], "q")


def _run_arms(
    tmp_path: pathlib.Path, chat: Any
) -> tuple[list[dict[str, Any]], pathlib.Path]:
    skill_path = tmp_path / "v2.md"
    skill_path.write_text("---\nname: v2\n---\n## Brief\nhi\n")
    out = tmp_path / "out"
    rows = run_arms(
        case_file={"cases": [{"id": "c"}]},
        cases=[{"id": "c"}],
        arms=[Arm("none", None), Arm("v2", skill_path)],
        runs=2,
        out=out,
        url="http://x/v1",
        model_id="m",
        load_skill=lambda p: object(),
        build_request=_stub_build_request,
        chat=chat,
    )
    return rows, out


def test_run_arms_writes_files_and_rows(tmp_path: pathlib.Path) -> None:
    def chat(*args: Any, **kwargs: Any) -> Reply:
        return Reply(
            text="1. finding", latency_s=0.1, prompt_tokens=1, completion_tokens=1
        )

    rows, out = _run_arms(tmp_path, chat)
    assert len(rows) == 4
    assert (out / "none" / "c.prompt.txt").exists()
    assert (out / "none" / "c__1.txt").read_text() == "1. finding"
    meta_none = json.loads((out / "none" / "c__1.json").read_text())
    meta_skill = json.loads((out / "v2" / "c__1.json").read_text())
    assert meta_none["skill_sha256"] is None
    assert meta_skill["skill_sha256"]


def test_run_arms_survives_an_oserror_from_chat(tmp_path: pathlib.Path) -> None:
    def chat(*args: Any, **kwargs: Any) -> Reply:
        raise OSError("server down")

    rows, _ = _run_arms(tmp_path, chat)
    assert rows == []
