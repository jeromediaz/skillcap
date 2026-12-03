"""The generic harness run loop and reports: arms, case files, scoring and
report writing. No app code and no network here; the caller injects the model
client and the skill/prompt builders."""

from __future__ import annotations

import json
import pathlib
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from . import model
from .checks import (
    DEFAULT_FINDING_PATTERN,
    Context,
    FenceCheck,
    loose_recall,
    loose_recall_missed,
    run_checks,
)


@dataclass(frozen=True)
class Arm:
    """One condition: a skill file, or ``None`` for the no-skill baseline."""

    label: str
    path: pathlib.Path | None


def parse_arm(spec: str) -> Arm:
    """``none``, ``path.md`` or ``label=path.md``."""
    if spec == "none":
        return Arm("none", None)
    label, sep, raw = spec.partition("=")
    path = pathlib.Path(raw if sep else spec)
    return Arm(label if sep else path.stem, path)


def load_cases(path: pathlib.Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text())
    if not data.get("cases"):
        raise SystemExit(f"{path}: no cases")
    return data


def case_facts(case_file: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    return {**case_file.get("facts_defaults", {}), **case.get("facts", {})}


def case_checks(
    case_file: dict[str, Any], case: dict[str, Any], baseline: bool = False
) -> list[dict[str, Any]]:
    """The case's check specs; the no-skill baseline skips those marked
    ``"skill_only": true`` (the skill's own output format cannot be asked of
    an arm that never saw it)."""
    specs = [*case_file.get("checks", []), *case.get("checks", [])]
    return [s for s in specs if not (baseline and s.get("skill_only"))]


def score_output(
    case_file: dict[str, Any],
    case: dict[str, Any],
    output: str,
    fence_check: FenceCheck | None,
    baseline: bool = False,
) -> dict[str, Any]:
    """Score one answer. With *baseline* (the no-skill arm) findings are read
    with the generic list pattern, so the grounding checks still bite on
    free-form prose."""
    facts = case_facts(case_file, case)
    pattern = DEFAULT_FINDING_PATTERN
    if not baseline:
        pattern = case_file.get("finding_pattern", pattern)
    ctx = Context(
        output=output, facts=facts, finding_pattern=pattern, fence_check=fence_check
    )
    results = run_checks(ctx, case_checks(case_file, case, baseline))
    flaws = facts.get("expected_flaws", [])
    hit, total = loose_recall(ctx.findings_text(), flaws)
    missed = loose_recall_missed(ctx.findings_text(), flaws)
    return {
        "pass": all(r.ok for r in results),
        "n_findings": len(ctx.findings()),
        "checks": [
            {"name": r.name, "ok": r.ok, "detail": r.detail, "skipped": r.skipped}
            for r in results
        ],
        "recall": [hit, total],
        "recall_missed": missed,
    }


def summarize(rows: list[dict[str, Any]]) -> str:
    """The per-arm table: pass rate, which checks failed how often, findings,
    loose recall, latency. With several runs per case, recall and findings are
    shown as a distribution: a stable "2 findings" and a coin-flip between 2
    and 5 read differently."""
    lines: list[str] = []
    for arm in sorted({r["arm"] for r in rows}):
        mine = [r for r in rows if r["arm"] == arm]
        failed = Counter(
            c["name"] for r in mine for c in r["score"]["checks"] if not c["ok"]
        )
        passed = sum(r["score"]["pass"] for r in mine)
        findings = [r["score"]["n_findings"] for r in mine]
        recall = [r["score"]["recall"] for r in mine if r["score"]["recall"][1]]
        latency = [
            r["meta"].get("latency_s") for r in mine if r["meta"].get("latency_s")
        ]
        multi = len(mine) > 1
        findings_part = (
            f" | findings {'/'.join(str(v) for v in sorted(findings))}"
            if multi
            else f" | findings {findings[0]}"
        )
        recall_part = ""
        if recall:
            total = recall[0][1]
            hits = sorted(h for h, _ in recall)
            recall_part = (
                f" | recall {'/'.join(str(h) for h in hits)}/{total}"
                if multi
                else f" | recall {hits[0]}/{total}"
            )
        lines.append(
            f"{arm}: {passed}/{len(mine)} runs pass all checks"
            + findings_part
            + recall_part
            + (f" | {sum(latency) / len(latency):.0f}s/run" if latency else "")
        )
        if failed:
            lines.append(
                "   failing checks: "
                + ", ".join(f"{name} x{n}" for name, n in failed.most_common())
            )
    return "\n".join(lines)


def review_markdown(rows: list[dict[str, Any]]) -> str:
    """Every output with its failed checks, for reading by eye: the checks do
    not tell a useful finding from a dull one. Each heading also lists which
    ``expected_flaws`` the finding lines missed, so the by-eye diff against
    the facts starts from what is missing."""
    parts: list[str] = []
    for row in sorted(rows, key=lambda r: (r["case"], r["arm"], r["run"])):
        bad = [
            f"{c['name']}: {c['detail']}" for c in row["score"]["checks"] if not c["ok"]
        ]
        missed = row["score"].get("recall_missed") or []
        parts.append(
            f"## {row['case']} / {row['arm']} / run {row['run']} "
            f"{'PASS' if row['score']['pass'] else 'FAIL'}"
            + (
                f" | recall {row['score']['recall'][0]}/{row['score']['recall'][1]}"
                f" missed: {', '.join(missed)}"
                if missed
                else ""
            )
            + "\n"
            + ("".join(f"- {b}\n" for b in bad))
            + f"\n{row['output']}\n"
        )
    return "\n".join(parts)


def write_reports(
    out: pathlib.Path,
    rows: list[dict[str, Any]],
    notes: Sequence[str] = (),
) -> None:
    slim = [{k: v for k, v in r.items() if k != "output"} for r in rows]
    payload: Any = slim
    if notes:
        # One extra entry carries the notes; the row list shape is unchanged.
        payload = [*slim, {"notes": list(notes)}]
    (out / "results.json").write_text(json.dumps(payload, indent=1, ensure_ascii=False))
    (out / "review.md").write_text(review_markdown(rows))
    summary = summarize(rows)
    (out / "summary.txt").write_text(
        "\n".join([*notes, summary]) + "\n" if notes else summary + "\n"
    )
    print("\n" + summary)
    print(f"\nread the outputs: {out / 'review.md'}")


def file_sha(path: pathlib.Path | None) -> str | None:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()[:16] if path else None


def run_arms(
    *,
    case_file: dict[str, Any],
    cases: list[dict[str, Any]],
    arms: list[Arm],
    runs: int,
    out: pathlib.Path,
    url: str,
    model_id: str,
    load_skill: Callable[[pathlib.Path], Any],
    build_request: Callable[
        [dict[str, Any], dict[str, Any], Any], tuple[list[dict[str, Any]], str]
    ],
    fence_check: FenceCheck | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    chat: Callable[..., model.Reply] = model.chat,
) -> list[dict[str, Any]]:
    """Arms x cases x runs against one server; writes the per-run files under
    ``out`` and returns the result rows (no reports)."""
    rows: list[dict[str, Any]] = []
    total = len(arms) * len(cases) * runs
    done = 0
    for arm in arms:
        skill = load_skill(arm.path) if arm.path else None
        (out / arm.label).mkdir(parents=True, exist_ok=True)
        for case in cases:
            messages, user_text = build_request(case_file, case, skill)
            (out / arm.label / f"{case['id']}.prompt.txt").write_text(user_text)
            for run in range(1, runs + 1):
                done += 1
                stem = out / arm.label / f"{case['id']}__{run}"
                try:
                    reply = chat(
                        url,
                        model_id,
                        messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                except OSError as exc:
                    print(f"[{done}/{total}] {arm.label} {case['id']} #{run}: {exc}")
                    continue
                stem.with_suffix(".txt").write_text(reply.text)
                meta = {
                    "latency_s": reply.latency_s,
                    "prompt_tokens": reply.prompt_tokens,
                    "completion_tokens": reply.completion_tokens,
                    "model": model_id,
                    "skill_sha256": file_sha(arm.path),
                }
                stem.with_suffix(".json").write_text(json.dumps(meta))
                score = score_output(
                    case_file,
                    case,
                    reply.text,
                    fence_check,
                    baseline=skill is None,
                )
                rows.append(
                    {
                        "arm": arm.label,
                        "case": case["id"],
                        "run": run,
                        "score": score,
                        "meta": meta,
                        "output": reply.text,
                    }
                )
                flag = "PASS" if score["pass"] else "FAIL"
                print(f"[{done}/{total}] {arm.label} {case['id']} #{run}: {flag}")
    return rows
