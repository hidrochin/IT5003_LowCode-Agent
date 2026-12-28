"""Turn evaluation results into LaTeX fragments for the report.

    uv run python report/make_tables.py                       # the default result dirs below
    uv run python report/make_tables.py results/<ab_dir> results/<planted_dir> ...
    uv run python report/make_tables.py qwen=results/<dir> gemini=results/<dir> ...

Each argument is a results directory written by `eval.evaluate` (A/B benchmark),
`eval.planted` (planted-error experiment), `scripts/ops_simulate.py` (operations simulation) or
`scripts/assistant_eval.py` (AP-assistant evaluation), optionally prefixed with `label=`; the kind
is detected from the content of summary.json. Without a label, one is derived from the model name
(letters before the first non-letter: `qwen3.5-9b-24k` -> `qwen`), plus `pl` for a planted run
(`qwenpl`); the other two are `ops` and `assistant`. Labels must be lowercase letters.
Arguments replace the defaults, so pass every directory the report needs.

Only `summary.json` (and `config.json`) are required. `records.jsonl` of an A/B run is read if
present, for one extra statistic (run-to-run differences in raw output).

Writes report/generated/ (wiped first, so stale tables never survive):
- results.tex            \\resdef{<key>}{<value>} for every number the text quotes; the report
                         reads them with \\res{<key>}, and a key with no value renders as a
                         visible \\pending box. Keys: <label>/<group>/<arm>/<metric>, see below.
- <label>_<group>_headline.tex, <label>_<group>_perfield.tex, <label>_groups.tex   (A/B)
- <label>_overall.tex, <label>_by_target.tex, <label>_by_mutation.tex, <label>_by_rules.tex,
  <label>_coverage.tex, <label>_notrepaired.tex                                  (planted)
- <label>_overview.tex, <label>_paths.tex, <label>_scenarios.tex, <label>_escaped.tex  (ops)
- <label>_cases.tex                                                              (assistant)
- models.tex             the models side by side, when there is more than one A/B run
- data_cord_exclusions.tex  from data/cord_provenance.json (tracked, CORD only)
- sources.tex            which result directories, commits and models produced the tables

When the local vn ground truth exists (data/local/, git-ignored), it also defines data/vn/*
(subset composition) and <label>/vnerr/* (classification of the vn errors) — counts only.

PRIVACY: the repo is public. A/B tables are aggregates; the planted "not repaired" table lists
per-record values, so it is written only for CORD records (vn rows are dropped with a note). The
ops tables name records only from the public CORD and synthetic subsets, and never print values or
error texts; the assistant table never prints questions, answers or expected facts.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from report.tables import common  # noqa: E402
from report.tables.assistant import assistant_tables  # noqa: E402
from report.tables.benchmark import ab_tables, model_comparison  # noqa: E402
from report.tables.common import Defs, code, rel, tabularx, tex, write  # noqa: E402
from report.tables.dataset import cord_provenance, vn_composition  # noqa: E402
from report.tables.operations import ops_tables  # noqa: E402
from report.tables.planted import planted_tables  # noqa: E402
from report.tables.prompts import prompt_files  # noqa: E402

# The final runs on the frozen dataset (18 vn + 30 cord), rerun 28 Dec 2026 from a clean commit.
DEFAULT_DIRS = (
    "results/20261228-220908_qwen3.5-9b-24k",
    "results/20261228-220909_planted_qwen3.5-9b-24k",
    "results/20261228-232138_gemma4-12b-32k",
    "results/20261228-232139_planted_gemma4-12b-32k",
)
# The operations simulation and the assistant evaluation. If set to None, their keys stay undefined
# (visible \pending boxes in the report).
DEFAULT_OPS_DIR: str | None = "results/20261228-221708_ops"
DEFAULT_ASSISTANT_DIR: str | None = "results/20261228-222241_assistant"


def kind_of(summary: Mapping[str, Any]) -> str | None:
    """Which script wrote this summary.json."""
    if "summary" in summary and "rows" in summary:
        return "ops"
    if "results" in summary and "by_lang" in summary:
        return "assistant"
    if "plan" in summary:
        return "planted"
    return "A/B" if "groups" in summary else None


TABLES = {"A/B": ab_tables, "planted": planted_tables, "ops": ops_tables,
          "assistant": assistant_tables}  # fmt: skip


def auto_label(summary: Mapping[str, Any], kind: str) -> str:
    if kind in ("ops", "assistant"):
        return kind
    model = (summary.get("meta") or {}).get("model") or "run"
    m = re.match(r"[A-Za-z]+", model)
    return (m.group(0).lower() if m else "run") + ("pl" if kind == "planted" else "")


def parse_arg(arg: str) -> tuple[str | None, Path]:
    label, sep, path = arg.partition("=")
    if not sep:
        label, path = None, arg
    p = Path(path)
    return label, p if p.is_absolute() else common.ROOT / p


def default_args() -> list[str]:
    return [*DEFAULT_DIRS, *(d for d in (DEFAULT_OPS_DIR, DEFAULT_ASSISTANT_DIR) if d)]


def main(argv: Sequence[str]) -> int:
    args = list(argv) or default_args()
    runs: dict[str, tuple[str, Path, Any]] = {}
    for arg in args:  # check every input before wiping the previous output
        label, run_dir = parse_arg(arg)
        summary_path = run_dir / "summary.json"
        if not summary_path.exists():
            print(f"error: {summary_path} not found", file=sys.stderr)
            return 1
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        kind = kind_of(summary)
        if kind is None:
            print(f"error: {summary_path} is not a known kind of summary", file=sys.stderr)
            return 1
        label = label or auto_label(summary, kind)
        if not re.fullmatch(r"[a-z]+", label):
            print(f"error: label {label!r} must be lowercase letters", file=sys.stderr)
            return 1
        if label in runs:
            print(f"error: label {label!r} used twice; pass label=dir", file=sys.stderr)
            return 1
        runs[label] = (kind, run_dir, summary)

    if common.OUT.exists():
        shutil.rmtree(common.OUT)
    common.OUT.mkdir(parents=True)
    defs: Defs = {}
    sources = []
    for label, (kind, run_dir, summary) in runs.items():
        TABLES[kind](label, run_dir, summary, defs)
        meta = summary.get("meta") or {}
        # the simulation and the assistant evaluation record no model or commit, only a date
        started = meta.get("started_at") or meta.get("started") or summary.get("created")
        sources.append((label, kind, rel(run_dir), {**meta, "started_at": started}))
        print(f"{label}: {kind} <- {rel(run_dir)}")
    models = [(label, summary["meta"]["model"]) for label, (kind, _, summary) in runs.items()
              if kind == "A/B"]  # fmt: skip
    if len(models) > 1:
        write("models", model_comparison(models, defs), [s[2] for s in sources])
    cord_provenance(defs)
    vn_composition(defs)

    lines = [f"\\resdef{{{k}}}{{{v}}}" for k, v in sorted(defs.items())]
    write("results", "\n".join(lines) + "\n", [s[2] for s in sources])
    write("sources", sources_table(sources), [s[2] for s in sources])
    prompt_files([common.ROOT / s[2] for s in sources if s[1] == "planted"])
    print(f"{len(defs)} result keys, {len(list(common.OUT.glob('*.tex')))} files -> {rel(common.OUT)}")
    return 0


def sources_table(sources: Sequence[tuple[str, str, str, Mapping[str, Any]]]) -> str:
    rows = [
        [code(label), kind, code(Path(path).name), code(meta["model"]) if meta.get("model") else "---",
         tex(meta.get("prompt_version") or "---"),
         (code(meta["git_commit"][:7]) if meta.get("git_commit") else "---")
         + ("*" if meta.get("git_dirty") else ""),
         tex((meta.get("started_at") or "---")[:10])]
        for label, kind, path, meta in sources
    ]  # fmt: skip
    return tabularx(r"l l L l l l l",
                    ["Label", "Kind", "Results directory", "Model", "Prompt", "Commit", "Date"],
                    rows, size=r"\footnotesize")  # fmt: skip


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
