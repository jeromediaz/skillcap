"""The ``skillcap`` command line: lint SKILL.md files and directories."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from skillcap.format import SkillRules, text_issues
from skillcap.frontmatter import parse_frontmatter


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="skillcap")
    sub = parser.add_subparsers(dest="command", required=True)
    lint = sub.add_parser("lint", help="lint SKILL.md files or directories")
    lint.add_argument("paths", nargs="+", metavar="PATH")
    lint.add_argument("--require-brief", action="store_true")
    lint.add_argument("--caps", action="store_true")
    lint.add_argument("--wikilinks", action="store_true")
    lint.add_argument("--no-spec-names", dest="spec_names", action="store_false")
    lint.add_argument("--input-kind", action="append", default=[])
    lint.add_argument("--run-on", action="append", default=[])
    return parser


def _rules(args: argparse.Namespace) -> SkillRules:
    return SkillRules(
        spec_names=args.spec_names,
        require_brief=args.require_brief,
        caps=args.caps,
        wikilinks=args.wikilinks,
        input_kinds=tuple(args.input_kind),
        run_on_surfaces=tuple(args.run_on),
    )


def _format_issue(path: str, issue: dict[str, Any]) -> str:
    line = f"{path}: {issue['severity']} {issue['code']}: {issue['message']}"
    if issue.get("line"):
        line += f" (line {issue['line']})"
    return line


def _lint_file(
    path: Path, display: str, rules: SkillRules, errors: int, warnings: int
) -> tuple[int, int]:
    text = path.read_text(encoding="utf-8")
    if text.startswith("---"):
        front, _ = parse_frontmatter(text)
        if not front:
            print(
                f"{display}: error invalid_front_matter: the --- front matter "
                "block is not valid YAML; quote values that contain a colon"
            )
            return errors + 1, warnings
        name = str(front.get("name") or "").strip()
        directory = path.resolve().parent.name
        if rules.spec_names and path.name == "SKILL.md" and name and name != directory:
            print(
                f"{display}: error name_mismatch: name {name!r} "
                f"does not match its directory {directory!r}"
            )
            errors += 1
    for issue in text_issues(text, rules=rules):
        if issue["severity"] == "error":
            errors += 1
        else:
            warnings += 1
        print(_format_issue(display, issue))
    return errors, warnings


def main(argv: list[str] | None = None) -> int:
    """Run the command line; return the exit code (1 when an error was seen)."""
    args = _build_parser().parse_args(argv)
    rules = _rules(args)
    files = 0
    errors = 0
    warnings = 0
    for raw in args.paths:
        path = Path(raw)
        if path.is_dir():
            skill = path / "SKILL.md"
            display = f"{raw}/SKILL.md"
            if not skill.is_file():
                print(
                    f"{display}: error missing_skill_file: no SKILL.md in this directory"
                )
                errors += 1
                continue
            errors, warnings = _lint_file(skill, display, rules, errors, warnings)
        else:
            errors, warnings = _lint_file(path, raw, rules, errors, warnings)
        files += 1
    print(f"{files} file(s), {errors} error(s), {warnings} warning(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
