"""Tests of the ``skillcap lint`` command line."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from skillcap.cli import main

MINIMAL = "---\nname: pdf-processing\ndescription: Extract text from PDF files. Use when handling PDFs.\n---\nRead the PDF with pdftotext, then summarise each page.\n"


def _skill_dir(tmp_path: Path, directory: str = "pdf-processing") -> Path:
    skill_dir = tmp_path / directory
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(MINIMAL, encoding="utf-8")
    return skill_dir


def test_clean_skill_through_dir_and_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    skill_dir = _skill_dir(tmp_path)
    assert main(["lint", str(skill_dir)]) == 0
    out = capsys.readouterr().out
    assert "1 file(s), 0 error(s), 0 warning(s)" in out
    assert main(["lint", str(skill_dir / "SKILL.md")]) == 0


def test_name_mismatch(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["lint", str(_skill_dir(tmp_path, "other"))]) == 1
    assert "name_mismatch" in capsys.readouterr().out


def test_a_missing_name_is_not_also_a_mismatch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    skill_dir = tmp_path / "pdf-processing"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "---\ndescription: d\n---\nx\n", encoding="utf-8"
    )
    assert main(["lint", str(skill_dir)]) == 1
    out = capsys.readouterr().out
    assert "missing_name" in out
    assert "name_mismatch" not in out


def test_a_relative_skill_md_compares_with_the_cwd_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(_skill_dir(tmp_path))
    assert main(["lint", "SKILL.md"]) == 0
    assert "name_mismatch" not in capsys.readouterr().out


def test_require_brief(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["lint", str(_skill_dir(tmp_path)), "--require-brief"]) == 1
    out = capsys.readouterr().out
    assert "missing_brief" in out


def test_invalid_front_matter(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    skill_dir = tmp_path / "pdf-processing"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text("---\nname: a: b\n---\nx\n", encoding="utf-8")
    assert main(["lint", str(skill_dir)]) == 1
    assert "invalid_front_matter" in capsys.readouterr().out


def test_missing_skill_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main(["lint", str(empty)]) == 1
    out = capsys.readouterr().out
    assert "missing_skill_file" in out
    assert f"{empty}/SKILL.md" in out


def test_run_on_surface(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    skill_dir = tmp_path / "pdf-processing"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        MINIMAL.replace(
            "description: Extract text from PDF files. Use when handling PDFs.\n---",
            "description: Extract text from PDF files. Use when handling PDFs.\n"
            "run_on: capture\n---",
        ),
        encoding="utf-8",
    )
    assert main(["lint", str(skill_dir), "--run-on", "capture"]) == 0
    assert "unknown_run_on" not in capsys.readouterr().out
    assert main(["lint", str(skill_dir)]) == 0
    assert "unknown_run_on" in capsys.readouterr().out


def test_non_skill_md_skips_dir_check(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    other = tmp_path / "other"
    other.mkdir()
    (other / "x.md").write_text(MINIMAL, encoding="utf-8")
    assert main(["lint", str(other / "x.md")]) == 0
    assert "name_mismatch" not in capsys.readouterr().out


def test_module_help() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "skillcap", "--help"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert "lint" in proc.stdout
