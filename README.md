# skillcap

Lint `SKILL.md` agent skills and A/B test them against a small or local model.

A skill in the [agentskills.io](https://agentskills.io/specification) format is a directory with a `SKILL.md` file: YAML front matter carrying `name` and `description`, then free Markdown instructions. Large hosted models cope with long, loosely structured skills. A 4-bit model on a laptop often doesn't, and you only find out by running it. skillcap was pulled out of a private application that runs skills on such a model, and it keeps the two tools that made those skills usable there: a linter that checks the format (plus optional size caps), and an offline harness that runs the same cases with and without a skill so you can see whether the skill helps.

It needs Python 3.12 or newer and depends on PyYAML only.

```bash
pip install skillcap
```

## Lint a skill

```bash
mkdir -p pdf-processing
cat > pdf-processing/SKILL.md <<'EOF'
---
name: pdf-processing
description: Extract text from PDF files. Use when handling PDFs.
---
Read the PDF with pdftotext, then summarise each page.
EOF

python -m skillcap lint pdf-processing
```

```
1 file(s), 0 error(s), 0 warning(s)
```

The exit code is 1 when any error is reported, so the command drops straight into CI. By default it applies the agentskills.io rules: `name` is 1 to 64 characters of lowercase letters, digits and single inner hyphens, and matches its directory; `description` is present and at most 1024 characters; `compatibility`, when set, is at most 500.

### The capped dialect

Small models do better with a short, fixed shape, so skillcap can enforce one on top of the standard. Each flag turns on one rule:

| Flag | Rule |
|---|---|
| `--require-brief` | A non-empty `## Brief` section must exist. It is the part a run sends with every request. |
| `--caps` | `## Brief` stays under 800 characters, every other `## ` section under 1500, the whole file under 8000 (a warning). |
| `--wikilinks` | `[[wikilinks]]` outside code fences are errors, for skills kept in a note vault where renaming a note would rewrite them. |
| `--input-kind KIND` | The optional `input` key must be one of the given kinds (repeat the flag). |
| `--run-on SURFACE` | The optional `run_on` key may only name these surfaces (repeat the flag). |
| `--no-spec-names` | Skip the agentskills.io name and length rules. |

```bash
python -m skillcap lint pdf-processing --require-brief --caps
```

```
pdf-processing/SKILL.md: error missing_brief: There is no non-empty `## Brief`: nothing would be added to the prompt.
1 file(s), 1 error(s), 0 warning(s)
```

## Use it from Python

```python
from skillcap.format import SkillRules, parse_skill_body, text_issues

text = open("pdf-processing/SKILL.md").read()

issues = text_issues(text)  # the agentskills.io rules
capped = SkillRules(spec_names=False, require_brief=True, caps=True)
issues = text_issues(text, rules=capped)  # your own dialect

skill = parse_skill_body(text, rules=capped)
skill.name, skill.description  # front matter
skill.text  # the whole body, never truncated
skill.brief, skill.sections  # the ## parts, truncated to the caps when `caps` is on
```

Each issue is a dict with `code`, `severity` (`error` or `warning`), `message`, and sometimes `line` or `section`.

## Test a skill against a model

`skillcap.harness` runs a set of cases through an OpenAI-compatible server (llama.cpp, vLLM, Ollama, LM Studio, a hosted API) once per arm: `none` is the baseline with no skill, every other arm sends a version of the skill. Mechanical checks then score each answer: a findings count, a regex that must or must not match, quotes that must appear in the input, diagram fences that must compile. They catch the usual failures of a small model, like invented elements and wrong counts; they can't tell you whether an answer is useful, so read the outputs too.

A case file lists the prompts and the checks. Checks at the top apply to every case; a case adds its own:

```json
{
  "checks": [{"type": "max_chars", "max": 4000}],
  "cases": [
    {
      "id": "scanned-invoice",
      "prompt": "Extract the invoice number and the total from this text: ...",
      "checks": [{"type": "regex_present", "patterns": ["INV-\\d+", "total"]}]
    }
  ]
}
```

```python
from pathlib import Path

from skillcap.format import parse_skill_body
from skillcap.harness import model
from skillcap.harness.runner import load_cases, parse_arm, run_arms, write_reports


def build_request(case_file, case, skill):
    system = skill.text if skill else None
    messages = model.build_messages(user_text=case["prompt"], system=system)
    return messages, case["prompt"]


url = model.base_url()  # SKILLCAP_LLM_BASE_URL, or http://localhost:11234/v1
case_file = load_cases(Path("cases.json"))
rows = run_arms(
    case_file=case_file,
    cases=case_file["cases"],
    arms=[parse_arm("none"), parse_arm("v1=pdf-processing/SKILL.md")],
    runs=5,
    out=Path("runs/today"),
    url=url,
    model_id=model.discover_model(url),
    load_skill=lambda path: parse_skill_body(path.read_text()),
    build_request=build_request,
)
write_reports(Path("runs/today"), rows)
```

`build_request` is yours on purpose: the harness should send the model exactly what your application sends, or the comparison means nothing. `write_reports` writes `summary.txt` (pass counts and failing checks per arm), `results.json` (every score) and `review.md` (each answer next to its checks). To check diagram fences, pass `fence_check=`: a function that takes a language and a source and returns `(True, "")`, `(False, error)`, or `(None, "")` when the renderer is unreachable.

The check types and their parameters live in `skillcap.harness.checks.CHECKS`.

## Chat commands

`skillcap.router` decides what a chat message that starts with `/skill <name>` or `/<name>` should do: route it to a skill, list the available skills, or answer with a notice (unknown skill, missing screenshot, image too large). It does no I/O. Your application passes the skill names, the attached files and a `RouterConfig` with its own image limits and wording.

## Status

0.x: the API can still change between minor versions. Issues and pull requests are welcome at [github.com/jeromediaz/skillcap](https://github.com/jeromediaz/skillcap).

## License

MIT
