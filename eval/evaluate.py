"""One-command A/B benchmark: single_pass vs self_correct over the frozen dataset.

    uv run python -m eval.evaluate [--runs 3] [--subset all|vn|cord] [--ids ...] [--limit N]
    uv run python -m eval.evaluate --report results/<dir>      # rebuild summary, no model calls

Every run × record calls each mode in turn and streams one line per mode to `records.jsonl`, so
the summary can always be rebuilt from that file. The core (`run_benchmark`, `summarize`,
`render_markdown`) takes injected mode functions and never imports the agent or the model
client; only `main()` does, so tests need neither.

The dataset is CORD (data/ground_truth.json, tracked) + vn (data/local/ground_truth_vn.json,
local only), loaded by `eval.dataset.load_ground_truth`. vn records are run with a client whose
response cache is data/local/cache/, so model answers about VN invoices never reach the tracked
data/cache/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from eval.dataset import (
    DATA_DIR,
    cache_dir_for,
    cord_gt_path,
    load_ground_truth,  # noqa: F401  (re-exported: the one loader for both files)
    vn_gt_path,
)
from eval.metrics import (
    COUNT_KEY,
    PairedChange,
    Ratio,
    Scores,
    cost_summary,
    critical_field_accuracy,
    field_accuracy,
    flagged_keys,
    invalid_rate,
    line_item_count_accuracy,
    mean_std,
    paired_change,
    paired_change_by_field,
    per_field_accuracy,
    restrict,
    score_record,
)
from src.llm import PROJECT_ROOT, ExtractionError, LLMConfig, load_images
from src.schema import (
    LINE_ITEM_FIELDS,
    SCALAR_FIELDS,
    CallStats,
    ExtractionResponse,
    GroundTruthRecord,
)

RESULTS_DIR = PROJECT_ROOT / "results"

BASELINE, CORRECTED = "single_pass", "self_correct"
MODE_ABBREV = {BASELINE: "sp", CORRECTED: "sc"}
MATH_RULES = ("line_item_math", "subtotal_sum", "grand_total")
FORMAT_RULES = ("date_format",)
SUBSET_ORDER = ("vn", "cord")
FIELD_ORDER = (*SCALAR_FIELDS, *(f"line_items.{f}" for f in LINE_ITEM_FIELDS), COUNT_KEY)

ModeFn = Callable[[list[bytes], int], ExtractionResponse]
# Fixed modes, or a function giving the modes for a record (main() routes vn to a local cache).
Modes = Mapping[str, ModeFn] | Callable[[GroundTruthRecord], Mapping[str, ModeFn]]
Loader = Callable[[GroundTruthRecord], list[bytes]]
Log = Callable[[str], None]


def stderr_log(line: str) -> None:
    # Looks up sys.stderr at call time so redirection (and pytest's capsys) sees the output.
    print(line, file=sys.stderr, flush=True)


# ---------------------------------------------------------------- per-record results


@dataclass
class RecordResult:
    """One run × record × mode. `response` is None when the extraction failed (`error` set)."""

    run_id: int
    id: str
    subset: str
    tier: str | None
    mode: str
    response: ExtractionResponse | None
    error: str | None
    scores: Scores
    stats: CallStats

    def to_json(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "id": self.id,
            "subset": self.subset,
            "tier": self.tier,
            "mode": self.mode,
            "response": self.response.model_dump(mode="json") if self.response else None,
            "error": self.error,
            "scores": self.scores,
            "stats": self.stats.model_dump(mode="json"),
        }

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> RecordResult:
        response = d.get("response")
        return cls(
            run_id=d["run_id"],
            id=d["id"],
            subset=d["subset"],
            tier=d.get("tier"),
            mode=d["mode"],
            response=ExtractionResponse.model_validate(response) if response else None,
            error=d.get("error"),
            scores=dict(d["scores"]),
            stats=CallStats.model_validate(d["stats"]),
        )


# ---------------------------------------------------------------- dataset


def select_records(
    records: Sequence[GroundTruthRecord],
    subset: str = "all",
    ids: Sequence[str] | None = None,
    limit: int | None = None,
) -> list[GroundTruthRecord]:
    """Filter by subset and ids (dataset order is kept), then keep the first `limit`."""
    if ids:
        missing = sorted(set(ids) - {r.id for r in records})
        if missing:
            raise ValueError(f"unknown record id(s): {', '.join(missing)}")
    out = [r for r in records if subset in ("all", r.subset) and (not ids or r.id in ids)]
    return out[:limit] if limit is not None else out


def image_loader(data_dir: Path = DATA_DIR) -> Loader:
    """Default loader: `src.llm.load_images(data_dir / gt.image)`."""
    return lambda gt: load_images(data_dir / gt.image)


# ---------------------------------------------------------------- running


def run_mode(
    gt: GroundTruthRecord, mode: str, fn: ModeFn, images: list[bytes], run_id: int
) -> RecordResult:
    """Call one mode on one record; an unparseable extraction becomes a scored failure."""
    try:
        response, error, stats = fn(images, run_id), None, None
    except ExtractionError as e:
        response, error, stats = None, str(e), e.stats
    return RecordResult(
        run_id=run_id,
        id=gt.id,
        subset=gt.subset,
        tier=gt.tier,
        mode=mode,
        response=response,
        error=error,
        scores=score_record(response.data if response else None, gt),
        stats=response.stats if response else stats,
    )


def run_benchmark(
    records: Sequence[GroundTruthRecord],
    modes: Modes,
    runs: int,
    load: Loader,
    on_result: Callable[[RecordResult], None] | None = None,
    log: Log | None = stderr_log,
) -> list[RecordResult]:
    """Run every mode on every record for run_id 0..runs-1, sequentially.

    Sequential on purpose: a local Ollama serves one request at a time. `on_result` sees each
    result as soon as it exists (used to stream records.jsonl). `modes` is a mapping, or a
    function of the record returning one (same mode names for every record).
    """
    results: list[RecordResult] = []
    images: dict[str, list[bytes]] = {}
    for run_id in range(runs):
        for i, gt in enumerate(records, 1):
            t0 = time.perf_counter()
            if gt.id not in images:
                images[gt.id] = load(gt)
            row = []
            record_modes = modes(gt) if callable(modes) else modes
            for mode, fn in record_modes.items():
                result = run_mode(gt, mode, fn, images[gt.id], run_id)
                row.append(result)
                if on_result:
                    on_result(result)
            results += row
            if log:
                log(
                    progress_line(
                        run_id, runs, i, len(records), gt.id, row, time.perf_counter() - t0
                    )
                )
    return results


def _mode_brief(r: RecordResult) -> str:
    name = MODE_ABBREV.get(r.mode, r.mode)
    if r.response is None:
        return f"{name} FAILED"
    n = len(r.response.validation_errors)
    steps = r.response.correction_log
    if not steps:
        return f"{name} {n} viol"
    outcomes = ", ".join(_step_outcome(s) for s in steps)
    return f"{name} {len(steps)} rev {outcomes} → {n} viol"


def _step_outcome(step) -> str:
    if step.violations_after is None:
        return "failed"
    return "accepted" if step.accepted else "rejected"


def progress_line(
    run_id: int, runs: int, i: int, n: int, rid: str, row: Sequence[RecordResult], elapsed: float
) -> str:
    """e.g. `[run 1/3  7/30] cord_007 sp 3 viol | sc 1 rev accepted → 0 viol | 24.3s`."""
    parts = [_mode_brief(r) for r in row] + [f"{elapsed:.1f}s"]
    return f"[run {run_id + 1}/{runs}  {i}/{n}] {rid} " + " | ".join(parts)


# ---------------------------------------------------------------- summary


def _ratio_stat(per_run: Sequence[Ratio]) -> dict[str, Any]:
    """Pooled counts over runs plus mean ± sample std of the per-run rates."""
    ms = mean_std(per_run)
    num, den = sum(r.numerator for r in per_run), sum(r.denominator for r in per_run)
    return {
        "numerator": num,
        "denominator": den,
        "rate": Ratio(num, den).rate,
        "mean": ms.mean,
        "std": ms.std,
        "n_runs": ms.n,
        "per_run": [[r.numerator, r.denominator] for r in per_run],
    }


def _ordered(groups: Iterable[str]) -> list[str]:
    present = set(groups)
    return [g for g in FIELD_ORDER if g in present] + sorted(present - set(FIELD_ORDER))


def _count(rows: Iterable[RecordResult], pred: Callable[[RecordResult], bool]) -> Ratio:
    rows = list(rows)
    return Ratio(sum(1 for r in rows if pred(r)), len(rows))


def _revised(r: RecordResult) -> bool:
    return bool(r.response and r.response.correction_log)


def _loop_summary(by_run: Sequence[list[RecordResult]]) -> dict[str, Any]:
    pooled = [r for rows in by_run for r in rows]
    steps = [s for r in pooled if r.response for s in r.response.correction_log]
    failed = sum(s.violations_after is None for s in steps)
    accepted = sum(s.accepted for s in steps)
    iterations = [r.response.iterations_used for r in pooled if r.response]

    def ended_valid(rows: list[RecordResult]) -> Ratio:
        return _count(rows, lambda r: bool(r.response and r.response.is_valid))

    return {
        "revision_triggered": _ratio_stat([_count(rows, _revised) for rows in by_run]),
        "steps": {
            "total": len(steps),
            "accepted": accepted,
            "rejected": len(steps) - accepted - failed,
            "failed": failed,
        },
        "mean_iterations": statistics.fmean(iterations) if iterations else None,
        "ended_valid": _ratio_stat([ended_valid(rows) for rows in by_run]),
        "revised_ended_valid": _ratio_stat(
            [ended_valid([r for r in rows if _revised(r)]) for rows in by_run]
        ),
    }


def _mode_summary(by_run: Sequence[list[RecordResult]]) -> dict[str, Any]:
    def stat(metric: Callable[[list[RecordResult]], Ratio]) -> dict[str, Any]:
        return _ratio_stat([metric(rows) for rows in by_run])

    pooled = [r for rows in by_run for r in rows]
    per_field = [per_field_accuracy(r.scores for r in rows) for rows in by_run]
    return {
        "n": len(pooled),
        "field_accuracy": stat(lambda rows: field_accuracy(r.scores for r in rows)),
        "critical_field_accuracy": stat(
            lambda rows: critical_field_accuracy(r.scores for r in rows)
        ),
        "line_item_count_accuracy": stat(
            lambda rows: line_item_count_accuracy(r.scores for r in rows)
        ),
        "invalid_rate": stat(lambda rows: invalid_rate(r.response for r in rows)),
        "math_invalid_rate": stat(
            lambda rows: invalid_rate((r.response for r in rows), MATH_RULES)
        ),
        "format_invalid_rate": stat(
            lambda rows: invalid_rate((r.response for r in rows), FORMAT_RULES)
        ),
        "extraction_failures": stat(lambda rows: _count(rows, lambda r: r.response is None)),
        "per_field": {
            g: _ratio_stat([pf.get(g, Ratio(0, 0)) for pf in per_field])
            for g in _ordered(g for pf in per_field for g in pf)
        },
        "cost": asdict(cost_summary(r.stats for r in pooled)),
        "loop": _loop_summary(by_run),
    }


def _paired_summary(
    rows: Sequence[RecordResult], run_ids: Sequence[int], baseline: str, corrected: str
) -> dict[str, Any] | None:
    """Paired change per run, by record id. Only ids present in both arms of a run are paired
    (an interrupted run can leave the last record with one arm); a failed extraction is still
    present, scored all-wrong.

    Variants: `excl_failed_baselines` drops records whose baseline extraction failed (the
    shared first call failed, so the loop never ran and could not fix them); `flagged` /
    `unflagged` split each record's keys by whether the validator flagged the field in the
    baseline output, i.e. where the loop was asked to revise versus where it was not.
    """
    pairs: list[tuple[RecordResult, RecordResult]] = []
    per_run_pairs: list[list[tuple[RecordResult, RecordResult]]] = []
    for run in run_ids:
        b = {r.id: r for r in rows if r.run_id == run and r.mode == baseline}
        c = {r.id: r for r in rows if r.run_id == run and r.mode == corrected}
        run_pairs = [(b[k], c[k]) for k in sorted(b.keys() & c.keys())]
        per_run_pairs.append(run_pairs)
        pairs += run_pairs
    if not pairs:
        return None

    def change(
        keep: Callable[[RecordResult], bool] = lambda b: True,
        keys: Callable[[RecordResult], Collection[str]] | None = None,
    ) -> list[PairedChange]:
        """Per-run PairedChange over pairs whose baseline passes `keep`, restricted to
        `keys(baseline)` when given."""
        out = []
        for run_pairs in per_run_pairs:
            bs, cs = {}, {}
            for b, c in run_pairs:
                if keep(b):
                    selected = keys(b) if keys else b.scores.keys()
                    bs[b.id], cs[b.id] = restrict(b.scores, selected), restrict(c.scores, selected)
            out.append(paired_change(bs, cs))
        return out

    def flagged(b: RecordResult) -> set[str]:
        violations = b.response.validation_errors if b.response else []
        return flagged_keys(violations, b.scores.keys())

    def stats(changes: list[PairedChange]) -> dict[str, Any]:
        return {
            "correction": _ratio_stat([ch.correction for ch in changes]),
            "regression": _ratio_stat([ch.regression for ch in changes]),
        }

    changes = change()
    by_field = [paired_change_by_field(*_score_maps(run_pairs)) for run_pairs in per_run_pairs]
    empty = paired_change({}, {})
    return {
        "baseline": baseline,
        "corrected": corrected,
        "n_pairs": len(pairs),
        "n_failed_baselines": sum(b.response is None for b, _ in pairs),
        "correction": _ratio_stat([ch.correction for ch in changes]),
        "regression": _ratio_stat([ch.regression for ch in changes]),
        "excl_failed_baselines": stats(change(keep=lambda b: b.response is not None)),
        "flagged": stats(change(keys=flagged)),
        "unflagged": stats(change(keys=lambda b: b.scores.keys() - flagged(b))),
        "per_field": {
            g: {
                "correction": _ratio_stat([bf.get(g, empty).correction for bf in by_field]),
                "regression": _ratio_stat([bf.get(g, empty).regression for bf in by_field]),
            }
            for g in _ordered(g for bf in by_field for g in bf)
        },
    }


def _score_maps(pairs: Sequence[tuple[RecordResult, RecordResult]]) -> tuple[dict, dict]:
    return {b.id: b.scores for b, _ in pairs}, {b.id: c.scores for b, c in pairs}


def _group_rows(results: Sequence[RecordResult]) -> dict[str, list[RecordResult]]:
    """`all`, each subset, then each subset/tier; empty groups are dropped."""
    groups = {"all": list(results)}
    for subset in SUBSET_ORDER:
        groups[subset] = [r for r in results if r.subset == subset]
        for tier in sorted({r.tier for r in results if r.subset == subset and r.tier}):
            groups[f"{subset}/{tier}"] = [
                r for r in results if r.subset == subset and r.tier == tier
            ]
    return {name: rows for name, rows in groups.items() if rows}


def _group_summary(rows: Sequence[RecordResult], modes: Sequence[str]) -> dict[str, Any]:
    run_ids = sorted({r.run_id for r in rows})
    out: dict[str, Any] = {
        "n_records": len({r.id for r in rows}),
        "n_runs": len(run_ids),
        "modes": {
            m: _mode_summary(
                [[r for r in rows if r.mode == m and r.run_id == run] for run in run_ids]
            )
            for m in modes
        },
        "paired": None,
    }
    if BASELINE in modes and CORRECTED in modes:
        out["paired"] = _paired_summary(rows, run_ids, BASELINE, CORRECTED)
    return out


META_KEYS = (
    "model",
    "base_url_host",
    "reasoning_effort",
    "temperature",
    "max_tokens",
    "prompt_version",
    "git_commit",
    "git_dirty",
    "ground_truth_sha256",
    "ground_truth_vn_sha256",
    "runs",
    "max_revisions",
    "subset",
    "started_at",
    "finished_at",
    "status",
)


def summarize(
    results: Sequence[RecordResult], config: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Everything in summary.json. Depends only on `results` and `config`, so rebuilding it
    from records.jsonl gives the same output."""
    modes = list(dict.fromkeys(r.mode for r in results))
    return {
        "meta": {k: (config or {}).get(k) for k in META_KEYS},
        "modes": modes,
        "run_ids": sorted({r.run_id for r in results}),
        "groups": {
            name: _group_summary(rows, modes) for name, rows in _group_rows(results).items()
        },
        "failures": [
            {"run_id": r.run_id, "id": r.id, "mode": r.mode, "error": r.error}
            for r in results
            if r.response is None
        ],
    }


# ---------------------------------------------------------------- markdown


def _pct_cell(s: Mapping[str, Any]) -> str:
    """`83.0% ± 1.2 (97/106)`: pooled rate ± sample std (pp) of the per-run rates, counts.

    The pooled rate leads rather than the mean of per-run rates: paired denominators differ
    between runs, and a mean that disagrees with the printed counts reads like an error.
    """
    counts = f"({s['numerator']}/{s['denominator']})"
    if s["rate"] is None:
        return f"n/a {counts}"
    std = f" ± {s['std'] * 100:.1f}" if s["std"] is not None else ""
    return f"{s['rate'] * 100:.1f}%{std} {counts}"


def _pp_delta(a: float | None, b: float | None) -> str:
    return "—" if a is None or b is None else f"{(b - a) * 100:+.1f} pp"


def _ratio_cell(s: Mapping[str, Any]) -> str:
    return str(Ratio(s["numerator"], s["denominator"]))


def _num(x: float | None, fmt: str) -> str:
    return "—" if x is None else format(x, fmt)


def _table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---"] + ["--:"] * (len(header) - 1)) + "|",
        *("| " + " | ".join(row) + " |" for row in rows),
    ]


HEADLINE_RATES = (
    ("field_accuracy", "Field accuracy"),
    ("critical_field_accuracy", "Critical-field accuracy¹"),
    ("line_item_count_accuracy", "Line-item count accuracy"),
    ("invalid_rate", "Invalid (any rule)"),
    ("math_invalid_rate", "Math-invalid"),
    ("format_invalid_rate", "Format-invalid (date)"),
    ("extraction_failures", "Extraction failures"),
)
PAIRED_ROWS = (
    (("correction",), "Correction success (wrong → right)²"),
    (("excl_failed_baselines", "correction"), "Correction success, excl. failed baselines²"),
    (("flagged", "correction"), "Correction success on rule-flagged fields³"),
    (("regression",), "**Regression (right → wrong)**²"),
    (("unflagged", "regression"), "Regression on unflagged fields³"),
)
COST_ROWS = (
    ("mean_calls", "Model calls / record", ".2f"),
    ("mean_total_tokens", "Tokens / record", ",.0f"),
    ("mean_latency_s", "Latency / record (s)", ".1f"),
)


def _headline(group: Mapping[str, Any], modes: Sequence[str]) -> list[str]:
    ms = group["modes"]
    paired = group["paired"]
    has_delta = paired is not None
    a, b = (ms[BASELINE], ms[CORRECTED]) if has_delta else (None, None)
    header = ["Metric", *modes] + (["Δ"] if has_delta else [])

    rows = []
    for key, label in HEADLINE_RATES:
        row = [label, *(_pct_cell(ms[m][key]) for m in modes)]
        if has_delta:
            row.append(_pp_delta(a[key]["rate"], b[key]["rate"]))
        rows.append(row)
    if has_delta:
        for path, label in PAIRED_ROWS:
            stat = paired
            for key in path:
                stat = stat[key]
            rows.append([label, *(_pct_cell(stat) if m == CORRECTED else "—" for m in modes), "—"])
    for key, label, fmt in COST_ROWS:
        row = [label, *(_num(ms[m]["cost"][key], fmt) for m in modes)]
        if has_delta:
            x, y = a["cost"][key], b["cost"][key]
            row.append("—" if x is None or y is None else format(y - x, "+" + fmt))
        rows.append(row)
    return _table(header, rows)


def _per_field(group: Mapping[str, Any], modes: Sequence[str]) -> list[str]:
    ms, paired = group["modes"], group["paired"]
    fields = _ordered(g for m in modes for g in ms[m]["per_field"])
    has_delta = paired is not None
    header = ["Field", *modes] + (["Δ", "Corrected", "Regressed"] if has_delta else [])
    rows = []
    for f in fields:
        cells = [ms[m]["per_field"].get(f) for m in modes]
        row = [f"`{f}`", *(_ratio_cell(c) if c else "—" for c in cells)]
        if has_delta:
            a, b = ms[BASELINE]["per_field"].get(f), ms[CORRECTED]["per_field"].get(f)
            row.append(_pp_delta(a and a["rate"], b and b["rate"]))
            pf = paired["per_field"].get(f)
            row += (
                [_ratio_cell(pf["correction"]), _ratio_cell(pf["regression"])] if pf else ["—", "—"]
            )
        rows.append(row)
    return _table(header, rows)


def _loop(group: Mapping[str, Any], mode: str) -> list[str]:
    loop = group["modes"][mode]["loop"]
    st = loop["steps"]
    mean_it = _num(loop["mean_iterations"], ".2f")
    return [
        f"- Records that triggered a revision: {_pct_cell(loop['revision_triggered'])}",
        f"- Revision calls: {st['total']} — accepted {st['accepted']}, rejected {st['rejected']} "
        f"(violations did not strictly decrease), failed {st['failed']} (unparseable output)",
        f"- Mean revisions per record: {mean_it}",
        f"- Records that ended valid: {_pct_cell(loop['ended_valid'])}; "
        f"of those revised: {_pct_cell(loop['revised_ended_valid'])}",
    ]


def _group_title(name: str, group: Mapping[str, Any]) -> str:
    labels = {"all": "All records (pooled)", "vn": "Vietnamese (`vn`)", "cord": "CORD-v2 (`cord`)"}
    label = labels.get(name) or "{} — {} tier".format(*name.split("/", 1))
    runs = group["n_runs"]
    n = group["n_records"]
    return f"{label} — {n} record{'s' if n != 1 else ''} × {runs} run{'s' if runs != 1 else ''}"


def render_markdown(summary: Mapping[str, Any]) -> str:
    meta, modes, groups = summary["meta"], summary["modes"], summary["groups"]
    commit = (meta.get("git_commit") or "unknown")[:10] + (
        " (dirty)" if meta.get("git_dirty") else ""
    )
    gt_sha = (meta.get("ground_truth_sha256") or "unknown")[:12]
    vn_sha = meta.get("ground_truth_vn_sha256")
    gt_sha += f"… + vn {vn_sha[:12]}" if vn_sha else "… (no vn file)"
    status = f" ({meta['status']})" if meta.get("status") and meta["status"] != "complete" else ""
    title = (
        f"{BASELINE} vs {CORRECTED}" if {BASELINE, CORRECTED} <= set(modes) else ", ".join(modes)
    )
    lines = [
        f"# Benchmark: {title}",
        "",
        f"- **Model:** `{meta.get('model')}` @ {meta.get('base_url_host')} — "
        f"reasoning_effort={meta.get('reasoning_effort')}, temperature={meta.get('temperature')}, "
        f"max_tokens={meta.get('max_tokens')}",
        f"- **Prompt version:** {meta.get('prompt_version')} · **Commit:** {commit} · "
        f"**Ground truth:** sha256 {gt_sha}",
        f"- **Date:** {meta.get('started_at')} → {meta.get('finished_at')}{status}",
        f"- **Runs:** {len(summary['run_ids'])} (run_id {', '.join(map(str, summary['run_ids'])) or '—'}) · "
        f"**Max revisions:** {meta.get('max_revisions')} · **Subset filter:** {meta.get('subset')}",
        "",
        "Rates: pooled over all runs ± sample std of the per-run rates (percentage points), "
        "then the pooled numerator/denominator; subsets are small, so read the counts "
        "(summary.json also has the mean of per-run rates). "
        f"Δ = {CORRECTED} − {BASELINE} (pooled rates). A failed extraction counts as every field "
        "wrong and the record invalid (any rule), but not math- or format-invalid. Invalid = the "
        "final record still breaks ≥ 1 rule; math = line_item_math / subtotal_sum / grand_total; "
        "format = date_format. Unlabeled fields "
        "(CORD has no vendor, number or date) are excluded, not counted wrong.",
        "",
        "¹ Critical fields = invoice_number, invoice_date, total_amount. Meaningful on `vn`, where "
        "all three are labeled; on `cord` only total_amount is, so there it is total accuracy.  ",
        f"² Paired on the same record and run: correction = field keys wrong in {BASELINE} that "
        f"{CORRECTED} gets right; regression = keys right in {BASELINE} that {CORRECTED} gets "
        "wrong. Consistent ≠ correct: a revision can break a right field to make the arithmetic work. "
        f"Excl. failed baselines drops records whose {BASELINE} extraction failed: the shared first "
        "call failed, so the loop never ran.  ",
        f"³ Keys split by whether the validator flagged the field in the {BASELINE} output "
        "(`line_items` flags every item field and the count). The loop asks for flagged fields "
        "only, so gains are expected there; a regression on unflagged fields means a later "
        "revision changed a field no baseline rule pointed at.",
        "",
    ]
    if not groups:
        lines.append("_No results._")
    for name, group in groups.items():
        lines += [f"## {_group_title(name, group)}", "", *_headline(group, modes), ""]
        lines += [
            f"### Per-field accuracy ({name}, pooled over runs)",
            "",
            *_per_field(group, modes),
            "",
        ]
        loop_modes = [
            m for m in modes if group["modes"][m]["loop"]["steps"]["total"] or m == CORRECTED
        ]
        for m in loop_modes:
            lines += [f"### Self-correction loop ({m})", "", *_loop(group, m), ""]
    if summary["failures"]:
        lines += ["## Extraction failures", ""]
        for f in summary["failures"]:
            first = (f["error"] or "").strip().splitlines()[:1]
            msg = first[0][:160] if first else ""
            lines.append(f"- run {f['run_id']} · {f['id']} · {f['mode']}: {msg}")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------- config and files


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=10, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def base_url_host(url: str) -> str:
    """Host[:port] only — never userinfo, path or query, where a key could hide."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    return f"{host}:{parts.port}" if parts.port else host


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def make_config(
    llm: LLMConfig,
    *,
    records: Sequence[GroundTruthRecord],
    runs: int,
    max_revisions: int,
    modes: Sequence[str],
    subset: str = "all",
    data_dir: Path = DATA_DIR,
) -> dict[str, Any]:
    """Run configuration for config.json. The API key is deliberately never copied.

    Both ground-truth files are hashed; the vn hash is None when the local file is absent.
    """
    from src.prompts import PROMPT_VERSION

    status = _git("status", "--porcelain")
    return {
        "model": llm.model,
        "base_url_host": base_url_host(llm.base_url),
        "reasoning_effort": llm.reasoning_effort,
        "temperature": llm.temperature,
        "max_tokens": llm.max_tokens,
        "prompt_version": PROMPT_VERSION,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "ground_truth_sha256": _sha256_file(cord_gt_path(data_dir))
        if cord_gt_path(data_dir).exists()
        else None,
        "ground_truth_vn_sha256": _sha256_file(vn_gt_path(data_dir))
        if vn_gt_path(data_dir).exists()
        else None,
        "runs": runs,
        "max_revisions": max_revisions,
        "modes": list(modes),
        "subset": subset,
        "record_ids": [r.id for r in records],
        "started_at": None,
        "finished_at": None,
        "status": None,
    }


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_records(path: Path) -> list[RecordResult]:
    with path.open(encoding="utf-8") as f:
        return [RecordResult.from_json(json.loads(line)) for line in f if line.strip()]


def write_summary(
    out_dir: Path, results: Sequence[RecordResult], config: Mapping[str, Any] | None
) -> dict[str, Any]:
    summary = summarize(results, config)
    _write_json(out_dir / "summary.json", summary)
    (out_dir / "summary.md").write_text(render_markdown(summary), encoding="utf-8")
    return summary


def rebuild_report(out_dir: Path) -> dict[str, Any]:
    """Recompute summary.json / summary.md from records.jsonl (+ config.json), no model calls."""
    out_dir = Path(out_dir)
    records_path = out_dir / "records.jsonl"
    if not records_path.exists():
        raise FileNotFoundError(f"{records_path} not found")
    config_path = out_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else None
    return write_summary(out_dir, read_records(records_path), config)


def execute(
    out_dir: Path,
    config: dict[str, Any],
    records: Sequence[GroundTruthRecord],
    modes: Modes,
    runs: int,
    load: Loader,
    log: Log | None = stderr_log,
) -> dict[str, Any]:
    """Run the benchmark into `out_dir`: config.json, streamed records.jsonl, summary.*.

    If the run is interrupted, the partial summary is still written (status "interrupted").
    """
    out_dir.mkdir(parents=True, exist_ok=False)
    config["started_at"], config["status"] = _now(), "running"
    _write_json(out_dir / "config.json", config)
    results: list[RecordResult] = []
    status = "interrupted"
    with (out_dir / "records.jsonl").open("w", encoding="utf-8") as f:

        def sink(r: RecordResult) -> None:
            results.append(r)
            f.write(json.dumps(r.to_json(), ensure_ascii=False) + "\n")
            f.flush()

        try:
            run_benchmark(records, modes, runs, load, on_result=sink, log=log)
            status = "complete"
        finally:
            config["finished_at"], config["status"] = _now(), status
            _write_json(out_dir / "config.json", config)
            summary = write_summary(out_dir, results, config)
    return summary


# ---------------------------------------------------------------- CLI


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", s).strip("-") or "model"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m eval.evaluate",
        description="A/B benchmark: single_pass vs self_correct on the frozen dataset. Writes "
        "results/<YYYYmmdd-HHMMSS>_<model>/ with config.json, records.jsonl, summary.json and "
        "summary.md. Model settings come from .env (BASE_URL, API_KEY, MODEL_NAME, "
        "REASONING_EFFORT).",
        epilog="Every model response is cached, keyed on model, prompt, image, run_id and sampling "
        "settings: CORD under data/cache/, vn under data/local/cache/ (local only, never "
        "committed). Re-running after an interruption replays finished calls from the cache "
        "(with their recorded tokens and latency) and only pays for the rest.",
    )
    p.add_argument("--runs", type=int, default=3, help="runs per record, run_id 0..N-1 (default 3)")
    p.add_argument("--subset", choices=["all", "vn", "cord"], default="all")
    p.add_argument(
        "--ids", nargs="+", metavar="ID", help="only these record ids, e.g. cord_001 vn_003"
    )
    p.add_argument("--limit", type=int, help="only the first N selected records")
    p.add_argument(
        "--max-revisions", type=int, default=2, help="self_correct revision cap (default 2)"
    )
    p.add_argument("--out", type=Path, default=RESULTS_DIR, help="parent results directory")
    p.add_argument(
        "--report",
        type=Path,
        metavar="DIR",
        help="rebuild summary.json/summary.md in DIR from records.jsonl, no model calls",
    )
    args = p.parse_args(argv)
    if args.runs < 1:
        p.error("--runs must be >= 1")
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be >= 1")
    if args.max_revisions < 0:
        p.error("--max-revisions must be >= 0")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.report:
        rebuild_report(args.report)
        print(f"Rebuilt {args.report / 'summary.md'}")
        return 0

    records = select_records(load_ground_truth().records, args.subset, args.ids, args.limit)
    if not records:
        print("No records selected.", file=sys.stderr)
        return 1

    from src.agent import self_correct, single_pass
    from src.llm import LLMClient

    llm = LLMConfig.from_env()

    def modes_for(client: LLMClient) -> dict[str, ModeFn]:
        return {
            BASELINE: lambda images, run_id: single_pass(images, client, run_id),
            CORRECTED: lambda images, run_id: self_correct(
                images, client, run_id, max_revisions=args.max_revisions
            ),
        }

    # Same config, one client per subset: only the cache directory differs (vn stays local).
    by_subset = {
        s: modes_for(LLMClient(llm, cache_dir=cache_dir_for(s)))
        for s in sorted({r.subset for r in records})
    }
    modes = next(iter(by_subset.values()))  # mode names; identical for every subset
    config = make_config(
        llm,
        records=records,
        runs=args.runs,
        max_revisions=args.max_revisions,
        modes=list(modes),
        subset=args.subset,
    )
    out_dir = args.out / f"{datetime.now():%Y%m%d-%H%M%S}_{_slug(llm.model)}"
    print(
        f"{len(records)} records × {args.runs} runs × {len(modes)} modes → {out_dir}",
        file=sys.stderr,
    )
    try:
        execute(
            out_dir, config, records, lambda gt: by_subset[gt.subset], args.runs, image_loader()
        )
    except KeyboardInterrupt:
        print(
            f"\nInterrupted; partial summary in {out_dir}. Re-running replays cached calls.",
            file=sys.stderr,
        )
        return 130
    print(f"Wrote {out_dir / 'summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
