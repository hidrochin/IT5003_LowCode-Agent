"""Controlled planted-error experiment: can the loop repair a known arithmetic error?

    uv run python -m eval.planted [--subset all|vn|cord] [--ids ...] [--limit N] [--seed 0]
    uv run python -m eval.planted --report results/<dir>     # rebuild summary, no model calls

On CORD every first pass already satisfies the rules, so the natural A/B never triggers the loop.
This experiment starts from those clean first passes (served from the response cache, so they
cost no model calls), plants one deterministic arithmetic error per trial, and runs the same
revision loop as self_correct (`src.agent.correct_record`: image + violations, flagged fields
only, accept only on a strict decrease, at most 2 revisions) from the planted record.

Because the pre-plant value is known, the outcome is measured exactly:
- cleared: the final record breaks no rule;
- repaired: the planted field is back at its pre-plant value (normalized compare);
- collateral: some other field differs from the pre-plant record;
- consistent-but-wrong: cleared, but the planted field was not restored (e.g. a different number
  was changed to make the arithmetic work). Consistent ≠ correct; this is the honesty metric.
"Repaired" means restored to what the model read before, not necessarily the ground truth;
ground-truth accuracy before the plant and after the loop is reported separately.

Planting is deterministic: each record × target draws from `random.Random` seeded with
(seed, record id, target), so a trial does not depend on which other records are selected.
Every target is tried on every clean record (zero tokens); a target is skipped when its field is
missing or zero, non-integer, or no mutation of it breaks a rule. Up to `per_record` applicable
targets are then chosen per record (seeded) and run.

Files in the results dir: config.json, plans.jsonl (one line per record: source record, every
target's plant or skip reason, the chosen targets), trials.jsonl (one line per trial), summary.*.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from eval.dataset import cache_dir_for, load_ground_truth
from eval.evaluate import (
    RESULTS_DIR,
    Loader,
    Log,
    _now,
    _num,
    _slug,
    _table,
    _write_json,
    image_loader,
    make_config,
    select_records,
    stderr_log,
)
from eval.metrics import (
    Ratio,
    cost_summary,
    field_accuracy,
    paired_change,
    score_record,
)
from eval.normalize import field_match
from src.llm import ExtractionError, LLMConfig
from src.schema import (
    LINE_ITEM_FIELDS,
    SCALAR_FIELDS,
    CallStats,
    ExtractionResponse,
    GroundTruthRecord,
    InvoiceData,
)
from src.validator import validate

# Targets, in report order. Item targets plant into one line item.
TARGETS = (
    "item_amount",
    "item_unit_price",
    "item_quantity",
    "subtotal",
    "tax_amount",
    "total_amount",
)
ITEM_TARGETS = {
    "item_amount": "amount",
    "item_unit_price": "unit_price",
    "item_quantity": "quantity",
}
MONEY_MUTATIONS = ("drop_digit", "times_ten", "transpose")
QUANTITY_MUTATIONS = ("plus_one", "times_ten")
MUTATIONS = (*MONEY_MUTATIONS, "plus_one")

SKIP_MISSING = "missing_or_zero"
SKIP_NON_INTEGER = "non_integer"
SKIP_NO_VIOLATION = "no_violation"
SKIP_REASONS = (SKIP_MISSING, SKIP_NON_INTEGER, SKIP_NO_VIOLATION)

OUTCOMES = ("repaired", "repaired_with_collateral", "consistent_but_wrong", "unresolved")

PER_RECORD = 3

_ITEM_PATH = re.compile(r"^line_items\[(\d+)\]\.(\w+)$")


# ---------------------------------------------------------------- mutations


def mutate(value: float, mutation: str) -> list[float]:
    """Every distinct value `mutation` can turn the integer `value` into (sorted; may be empty).

    drop_digit: one digit removed (25000 -> 2000, 2500, 5000); times_ten: an extra zero;
    transpose: two adjacent different digits swapped (25000 -> 20500, 52000), no leading zero;
    plus_one: value + 1 (quantities). Results are positive and differ from `value`.
    """
    v = int(value)
    digits = str(v)
    if mutation == "times_ten":
        out = {v * 10}
    elif mutation == "plus_one":
        out = {v + 1}
    elif mutation == "drop_digit":
        candidates = [digits[:i] + digits[i + 1 :] for i in range(len(digits))]
        out = {int(s) for s in candidates if s and s[0] != "0"}
    elif mutation == "transpose":
        candidates = [
            digits[:i] + digits[i + 1] + digits[i] + digits[i + 2 :]
            for i in range(len(digits) - 1)
            if digits[i] != digits[i + 1]
        ]
        out = {int(s) for s in candidates if s[0] != "0"}
    else:
        raise ValueError(f"unknown mutation: {mutation!r}")
    return sorted(float(x) for x in out if x > 0 and x != v)


# ---------------------------------------------------------------- paths


def get_path(data: InvoiceData, path: str) -> Any:
    """Value at a scalar name or `line_items[i].field`; None if the item does not exist."""
    if m := _ITEM_PATH.match(path):
        i = int(m[1])
        return getattr(data.line_items[i], m[2]) if i < len(data.line_items) else None
    return getattr(data, path)


def set_path(data: InvoiceData, path: str, value: Any) -> InvoiceData:
    """A deep copy of `data` with `path` set to `value`."""
    out = data.model_copy(deep=True)
    if m := _ITEM_PATH.match(path):
        setattr(out.line_items[int(m[1])], m[2], value)
    else:
        setattr(out, path, value)
    return out


def differing_paths(before: InvoiceData, after: InvoiceData) -> list[str]:
    """Paths whose values differ after normalization (eval.normalize.field_match); an item
    count change is reported as `line_items` (items are then not compared one by one)."""
    out = [f for f in SCALAR_FIELDS if not field_match(f, getattr(after, f), getattr(before, f))]
    if len(before.line_items) != len(after.line_items):
        out.append("line_items")
    else:
        out += [
            f"line_items[{i}].{f}"
            for i, (a, b) in enumerate(zip(before.line_items, after.line_items))
            for f in LINE_ITEM_FIELDS
            if not field_match(f, getattr(b, f), getattr(a, f))
        ]
    return out


# ---------------------------------------------------------------- planting


@dataclass(frozen=True)
class Plant:
    target: str
    mutation: str
    path: str
    original: float
    planted: float
    rules: tuple[str, ...]  # rules the planted record breaks

    def apply(self, data: InvoiceData) -> InvoiceData:
        return set_path(data, self.path, self.planted)

    def to_json(self) -> dict[str, Any]:
        return {**asdict(self), "rules": list(self.rules)}

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> Plant:
        return cls(**{**d, "rules": tuple(d["rules"])})


def _target_paths(data: InvoiceData, target: str) -> list[str]:
    if target in ITEM_TARGETS:
        return [f"line_items[{i}].{ITEM_TARGETS[target]}" for i in range(len(data.line_items))]
    return [target]


def plan_target(data: InvoiceData, target: str, rng: random.Random) -> Plant | str:
    """One plant for `target` in a rule-consistent record, or the reason it is skipped.

    Candidate paths hold a non-zero value. A mutation is drawn among those with at least one
    candidate value that breaks a rule, then one such (path, value) is drawn.
    """
    paths = [p for p in _target_paths(data, target) if get_path(data, p)]
    if not paths:
        return SKIP_MISSING
    paths = [p for p in paths if float(get_path(data, p)).is_integer()]
    if not paths:
        return SKIP_NON_INTEGER
    mutations = QUANTITY_MUTATIONS if target == "item_quantity" else MONEY_MUTATIONS
    by_mutation: dict[str, list[tuple[str, float, tuple[str, ...]]]] = {}
    for mutation in mutations:
        for path in paths:
            for value in mutate(get_path(data, path), mutation):
                violations = validate(set_path(data, path, value))
                if violations:
                    rules = tuple(dict.fromkeys(v.rule for v in violations))
                    by_mutation.setdefault(mutation, []).append((path, value, rules))
    if not by_mutation:
        return SKIP_NO_VIOLATION
    mutation = rng.choice(sorted(by_mutation))
    path, value, rules = rng.choice(by_mutation[mutation])
    return Plant(target, mutation, path, float(get_path(data, path)), value, rules)


def plan_record(
    record_id: str, data: InvoiceData, seed: int = 0, per_record: int = PER_RECORD
) -> tuple[dict[str, Plant | str], list[str]]:
    """Every target's plant or skip reason, and the (up to `per_record`) targets chosen to run,
    in TARGETS order. Deterministic in (seed, record_id, data)."""
    plans = {
        t: plan_target(data, t, random.Random(f"planted:{seed}:{record_id}:{t}")) for t in TARGETS
    }
    applicable = [t for t in TARGETS if isinstance(plans[t], Plant)]
    chosen = random.Random(f"planted:{seed}:{record_id}:select").sample(
        applicable, min(per_record, len(applicable))
    )
    return plans, [t for t in TARGETS if t in chosen]


# ---------------------------------------------------------------- judging one trial


def judge(
    source: InvoiceData, plant: Plant, response: ExtractionResponse, gt: GroundTruthRecord
) -> dict[str, Any]:
    """Trial metrics: compare the loop's final record with the pre-plant source."""
    final = response.data
    field = plant.path.rsplit(".", 1)[-1]
    final_value = get_path(final, plant.path)
    # After an item-count change, item i may be a different item: not counted as restored.
    aligned = len(final.line_items) == len(source.line_items) or not _ITEM_PATH.match(plant.path)
    repaired = aligned and field_match(field, final_value, plant.original)
    collateral = [p for p in differing_paths(source, final) if p != plant.path]
    cleared = response.is_valid
    if not cleared:
        outcome = "unresolved"
    elif not repaired:
        outcome = "consistent_but_wrong"
    else:
        outcome = "repaired_with_collateral" if collateral else "repaired"
    return {
        "final_value": final_value,
        "cleared": cleared,
        "repaired": repaired,
        "collateral_paths": collateral,
        "outcome": outcome,
        "scores_source": score_record(source, gt),
        "scores_planted": score_record(plant.apply(source), gt),
        "scores_final": score_record(final, gt),
    }


# ---------------------------------------------------------------- running

# (images, run_id) -> (first-pass response, served from cache?) ; None = unknown
FirstPassFn = Callable[[list[bytes], int], tuple[ExtractionResponse, bool | None]]
# (planted record, images, run_id) -> loop response; `stats` covers the revision calls only
CorrectFn = Callable[[InvoiceData, list[bytes], int], ExtractionResponse]
# A function of the record, so main() can route vn to a client with a local cache.
Fns = Callable[[GroundTruthRecord], tuple[FirstPassFn, CorrectFn]]


def run_planted(
    records: Sequence[GroundTruthRecord],
    fns: Fns,
    load: Loader,
    *,
    seed: int = 0,
    per_record: int = PER_RECORD,
    run_id: int = 0,
    on_plan: Callable[[dict], None] | None = None,
    on_trial: Callable[[dict], None] | None = None,
    log: Log | None = stderr_log,
) -> tuple[list[dict], list[dict]]:
    """For each record: first pass, plan, run the chosen trials. Returns (plans, trials) rows.

    A record whose first pass fails or breaks a rule is not a clean source and gets no trials.
    """
    plans: list[dict] = []
    trials: list[dict] = []
    for i, gt in enumerate(records, 1):
        t0 = time.perf_counter()
        first_pass, correct = fns(gt)
        images = load(gt)
        row: dict[str, Any] = {"id": gt.id, "subset": gt.subset, "tier": gt.tier, "run_id": run_id}
        try:
            first, cached = first_pass(images, run_id)
        except ExtractionError as e:
            row |= {"status": "first_pass_failed", "first_pass_cached": None, "error": str(e)}
            first = None
        if first is not None:
            row["first_pass_cached"] = cached
            row["source"] = first.data.model_dump(mode="json")
            if first.validation_errors:
                row["status"] = "first_pass_invalid"
                row["source_rules"] = [v.rule for v in first.validation_errors]
            else:
                plan, chosen = plan_record(gt.id, first.data, seed, per_record)
                row |= {
                    "status": "ok",
                    "plans": {
                        t: p.to_json() if isinstance(p, Plant) else {"skip": p}
                        for t, p in plan.items()
                    },
                    "chosen": chosen,
                }
        plans.append(row)
        if on_plan:
            on_plan(row)

        briefs = []
        for target in row.get("chosen", []):
            plant = Plant.from_json(row["plans"][target])
            response = correct(plant.apply(first.data), images, run_id)
            trial = {
                "id": gt.id,
                "subset": gt.subset,
                "tier": gt.tier,
                "run_id": run_id,
                "plant": plant.to_json(),
                "response": response.model_dump(mode="json"),
                **judge(first.data, plant, response, gt),
            }
            trials.append(trial)
            briefs.append(f"{target}/{plant.mutation} → {trial['outcome']}")
            if on_trial:
                on_trial(trial)
        if log:
            what = ", ".join(briefs) if briefs else row["status"]
            cache = {True: "cached", False: "UNCACHED", None: "-"}[row.get("first_pass_cached")]
            log(
                f"[{i}/{len(records)}] {gt.id} first pass {cache} | {what} | "
                f"{time.perf_counter() - t0:.1f}s"
            )
    return plans, trials


# ---------------------------------------------------------------- summary


def _rate(num: int, den: int) -> dict[str, Any]:
    return {"numerator": num, "denominator": den, "rate": Ratio(num, den).rate}


def _ratio(r: Ratio) -> dict[str, Any]:
    return _rate(r.numerator, r.denominator)


def _trial_group(trials: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(trials)
    outcomes = Counter(t["outcome"] for t in trials)
    steps = [s for t in trials for s in t["response"]["correction_log"]]
    failed = sum(s["violations_after"] is None for s in steps)
    accepted = sum(s["accepted"] for s in steps)
    stats = [CallStats.model_validate(t["response"]["stats"]) for t in trials]

    def acc(key: str):
        return field_accuracy(t[key] for t in trials)

    before = {i: t["scores_source"] for i, t in enumerate(trials)}
    after = {i: t["scores_final"] for i, t in enumerate(trials)}
    change = paired_change(before, after)
    return {
        "n": n,
        "cleared": _rate(sum(t["cleared"] for t in trials), n),
        "repaired": _rate(sum(t["repaired"] for t in trials), n),
        "collateral": _rate(sum(bool(t["collateral_paths"]) for t in trials), n),
        "consistent_but_wrong": _rate(outcomes["consistent_but_wrong"], n),
        "outcomes": {o: _rate(outcomes[o], n) for o in OUTCOMES},
        "steps": {
            "total": len(steps),
            "accepted": accepted,
            "rejected": len(steps) - accepted - failed,
            "failed": failed,
        },
        "mean_revisions": statistics.fmean(len(t["response"]["correction_log"]) for t in trials)
        if trials
        else None,
        "cost": asdict(cost_summary(stats)),
        "gt": {
            "accuracy_source": _ratio(acc("scores_source")),
            "accuracy_planted": _ratio(acc("scores_planted")),
            "accuracy_final": _ratio(acc("scores_final")),
            # vs the pre-plant record: keys right before the plant that are wrong after the loop
            "regression": _ratio(change.regression),
            "correction": _ratio(change.correction),
        },
    }


def _plan_summary(plans: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    status = Counter(p["status"] for p in plans)
    ok = [p for p in plans if p["status"] == "ok"]
    targets = {}
    for t in TARGETS:
        entries = [p["plans"][t] for p in ok]
        skips = Counter(e["skip"] for e in entries if "skip" in e)
        targets[t] = {
            "applicable": sum("skip" not in e for e in entries),
            "chosen": sum(t in p["chosen"] for p in ok),
            "skipped": {r: skips[r] for r in SKIP_REASONS},
        }
    cached = [p["first_pass_cached"] for p in plans if p.get("first_pass_cached") is not None]
    return {
        "n_records": len(plans),
        "status": {s: status[s] for s in ("ok", "first_pass_invalid", "first_pass_failed")},
        "not_clean": [
            {"id": p["id"], "status": p["status"], "rules": p.get("source_rules")}
            for p in plans
            if p["status"] != "ok"
        ],
        "first_pass_cached": _rate(sum(cached), len(cached)),
        "targets": targets,
    }


def summarize(
    plans: Sequence[Mapping[str, Any]],
    trials: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Everything in summary.json; depends only on the rows and config, so it can be rebuilt."""
    config = config or {}
    meta_keys = (
        "model", "base_url_host", "reasoning_effort", "temperature", "max_tokens",
        "prompt_version", "git_commit", "git_dirty", "ground_truth_sha256",
        "ground_truth_vn_sha256", "max_revisions", "subset", "seed", "per_record", "run_id",
        "started_at", "finished_at", "status",
    )  # fmt: skip
    subsets = [s for s in ("vn", "cord") if any(t["subset"] == s for t in trials)]
    by_subset = {s: _trial_group([t for t in trials if t["subset"] == s]) for s in subsets}
    return {
        "meta": {k: config.get(k) for k in meta_keys},
        "plan": _plan_summary(plans),
        "overall": _trial_group(trials),
        "by_subset": by_subset if len(subsets) > 1 else {},
        "by_target": {
            t: _trial_group(rows)
            for t in TARGETS
            if (rows := [x for x in trials if x["plant"]["target"] == t])
        },
        "by_mutation": {
            m: _trial_group(rows)
            for m in MUTATIONS
            if (rows := [x for x in trials if x["plant"]["mutation"] == m])
        },
        "by_rules": {
            r: _trial_group(rows)
            for r in sorted({"+".join(x["plant"]["rules"]) for x in trials})
            if (rows := [x for x in trials if "+".join(x["plant"]["rules"]) == r])
        },
        "not_repaired": [
            {
                "id": t["id"],
                "target": t["plant"]["target"],
                "mutation": t["plant"]["mutation"],
                "path": t["plant"]["path"],
                "original": t["plant"]["original"],
                "planted": t["plant"]["planted"],
                "final": t["final_value"],
                "outcome": t["outcome"],
                "collateral_paths": t["collateral_paths"],
                "steps": [
                    _step_brief(s) for s in t["response"]["correction_log"]
                ],
            }
            for t in trials
            if t["outcome"] != "repaired"
        ],
    }


def _step_brief(step: Mapping[str, Any]) -> str:
    if step["violations_after"] is None:
        return "failed"
    verdict = "accepted" if step["accepted"] else "rejected"
    return f"{step['violations_before']}→{step['violations_after']} {verdict}"


# ---------------------------------------------------------------- markdown


def _pct(s: Mapping[str, Any]) -> str:
    if s["rate"] is None:
        return f"n/a ({s['numerator']}/{s['denominator']})"
    return f"{s['rate'] * 100:.1f}% ({s['numerator']}/{s['denominator']})"


def _outcome_rows(groups: Mapping[str, Mapping[str, Any]]) -> list[list[str]]:
    return [
        [
            label,
            str(g["n"]),
            _pct(g["cleared"]),
            _pct(g["repaired"]),
            _pct(g["outcomes"]["repaired"]),
            _pct(g["consistent_but_wrong"]),
            _pct(g["collateral"]),
            _pct(g["outcomes"]["unresolved"]),
            _num(g["mean_revisions"], ".2f"),
            _num(g["cost"]["mean_total_tokens"], ",.0f"),
            _num(g["cost"]["mean_latency_s"], ".1f"),
        ]
        for label, g in groups.items()
    ]


OUTCOME_HEADER = (
    "Group", "Trials", "Cleared", "Repaired", "Repaired, no collateral",
    "**Consistent-but-wrong**", "Collateral", "Unresolved", "Revisions", "Tokens", "Latency (s)",
)  # fmt: skip


def render_markdown(summary: Mapping[str, Any]) -> str:
    meta, plan, overall = summary["meta"], summary["plan"], summary["overall"]
    commit = (meta.get("git_commit") or "unknown")[:10] + (
        " (dirty)" if meta.get("git_dirty") else ""
    )
    status = f" ({meta['status']})" if meta.get("status") and meta["status"] != "complete" else ""
    lines = [
        "# Planted-error experiment",
        "",
        f"- **Model:** `{meta.get('model')}` @ {meta.get('base_url_host')} — "
        f"reasoning_effort={meta.get('reasoning_effort')}, temperature={meta.get('temperature')}, "
        f"max_tokens={meta.get('max_tokens')}",
        f"- **Prompt version:** {meta.get('prompt_version')} · **Commit:** {commit} · "
        f"**Seed:** {meta.get('seed')} · **Trials per record:** ≤ {meta.get('per_record')} · "
        f"**First pass run_id:** {meta.get('run_id')} · **Max revisions:** "
        f"{meta.get('max_revisions')} · **Subset filter:** {meta.get('subset')}",
        f"- **Date:** {meta.get('started_at')} → {meta.get('finished_at')}{status}",
        f"- **Records:** {plan['n_records']} selected, {plan['status']['ok']} with a clean first "
        f"pass (0 violations) used as sources; first pass served from cache: "
        f"{_pct(plan['first_pass_cached'])}",
        "",
        "One arithmetic error is planted per trial into a clean first-pass record; the "
        "self-correction loop then runs from the planted record (image + violations, flagged "
        "fields only, strict-decrease acceptance, ≤ 2 revisions). **Cleared** = final record "
        "breaks no rule. **Repaired** = planted field back at its pre-plant value. **Collateral** "
        "= any other field differs from the pre-plant record. **Consistent-but-wrong** = cleared "
        "but not repaired: the arithmetic works again but the record is not the one the model "
        "first read. Unresolved = still breaks a rule. Tokens / latency are per trial, revision "
        "calls only (the first pass is reused).",
        "",
        "## Outcomes",
        "",
        *_table(OUTCOME_HEADER, _outcome_rows({"**All trials**": overall})),
        "",
    ]
    for title, key in (
        ("By subset", "by_subset"),
        ("By error target", "by_target"),
        ("By mutation", "by_mutation"),
        ("By rules the plant broke", "by_rules"),
    ):
        if summary[key]:
            lines += [
                f"### {title}",
                "",
                *_table(
                    OUTCOME_HEADER,
                    _outcome_rows({f"`{k}`": g for k, g in summary[key].items()}),
                ),
                "",
            ]
    st = overall["steps"]
    gt = overall["gt"]
    lines += [
        f"Revision calls: {st['total']} — accepted {st['accepted']}, rejected {st['rejected']}, "
        f"failed {st['failed']} (unparseable output).",
        "",
        "## Ground-truth accuracy (labeled fields, pooled over trials)",
        "",
        "Repaired means restored to the pre-plant extraction, which can itself be wrong; this "
        "table scores against the labels. Regression = keys right before the plant and wrong "
        "after the loop.",
        "",
        *_table(
            ["Stage", "Field accuracy"],
            [
                ["Before plant (clean first pass)", _pct(gt["accuracy_source"])],
                ["Planted", _pct(gt["accuracy_planted"])],
                ["After the loop", _pct(gt["accuracy_final"])],
                ["**Regression vs before plant**", _pct(gt["regression"])],
                ["Wrong before plant, right after", _pct(gt["correction"])],
            ],
        ),
        "",
        "## Plant coverage (zero tokens; every target tried on every clean record)",
        "",
        *_table(
            ["Target", "Applicable", "Chosen", *(f"Skip: {r}" for r in SKIP_REASONS)],
            [
                [f"`{t}`", str(x["applicable"]), str(x["chosen"])]
                + [str(x["skipped"][r]) for r in SKIP_REASONS]
                for t, x in plan["targets"].items()
            ],
        ),
        "",
    ]
    if plan["not_clean"]:
        lines.append("Records without a clean first pass (no trials): " + ", ".join(
            f"{p['id']} ({p['status']}{': ' + ', '.join(p['rules']) if p['rules'] else ''})"
            for p in plan["not_clean"]
        ) + ".")
        lines.append("")
    lines += ["## Trials not cleanly repaired", ""]
    if not summary["not_repaired"]:
        lines.append("_None._")
    else:
        lines += _table(
            ["Record", "Target / mutation", "Path", "Original → planted → final", "Outcome",
             "Collateral", "Steps"],
            [
                [
                    t["id"],
                    f"{t['target']} / {t['mutation']}",
                    f"`{t['path']}`",
                    f"{_fmtn(t['original'])} → {_fmtn(t['planted'])} → {_fmtn(t['final'])}",
                    t["outcome"],
                    ", ".join(f"`{p}`" for p in t["collateral_paths"]) or "—",
                    ", ".join(t["steps"]) or "—",
                ]
                for t in summary["not_repaired"]
            ],
        )  # fmt: skip
    lines.append("")
    return "\n".join(lines)


def _fmtn(x: Any) -> str:
    return "null" if x is None else f"{x:.15g}" if isinstance(x, float) else str(x)


# ---------------------------------------------------------------- files


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_summary(
    out_dir: Path, plans: Sequence[dict], trials: Sequence[dict], config: Mapping | None
) -> dict[str, Any]:
    summary = summarize(plans, trials, config)
    _write_json(out_dir / "summary.json", summary)
    (out_dir / "summary.md").write_text(render_markdown(summary), encoding="utf-8")
    return summary


def rebuild_report(out_dir: Path) -> dict[str, Any]:
    """Recompute summary.json / summary.md from plans.jsonl + trials.jsonl, no model calls."""
    out_dir = Path(out_dir)
    for name in ("plans.jsonl", "trials.jsonl"):
        if not (out_dir / name).exists():
            raise FileNotFoundError(f"{out_dir / name} not found")
    config_path = out_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else None
    return write_summary(
        out_dir, _read_jsonl(out_dir / "plans.jsonl"), _read_jsonl(out_dir / "trials.jsonl"), config
    )


def execute(
    out_dir: Path,
    config: dict[str, Any],
    records: Sequence[GroundTruthRecord],
    fns: Fns,
    load: Loader,
    log: Log | None = stderr_log,
) -> dict[str, Any]:
    """Run into `out_dir` (streamed jsonl); a partial summary is written if interrupted."""
    out_dir.mkdir(parents=True, exist_ok=False)
    config["started_at"], config["status"] = _now(), "running"
    _write_json(out_dir / "config.json", config)
    plans: list[dict] = []
    trials: list[dict] = []
    status = "interrupted"
    with (
        (out_dir / "plans.jsonl").open("w", encoding="utf-8") as pf,
        (out_dir / "trials.jsonl").open("w", encoding="utf-8") as tf,
    ):

        def sink(rows: list[dict], f) -> Callable[[dict], None]:
            def write(row: dict) -> None:
                rows.append(row)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()

            return write

        try:
            run_planted(
                records,
                fns,
                load,
                seed=config["seed"],
                per_record=config["per_record"],
                run_id=config["run_id"],
                on_plan=sink(plans, pf),
                on_trial=sink(trials, tf),
                log=log,
            )
            status = "complete"
        finally:
            config["finished_at"], config["status"] = _now(), status
            _write_json(out_dir / "config.json", config)
            summary = write_summary(out_dir, plans, trials, config)
    return summary


# ---------------------------------------------------------------- CLI


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m eval.planted",
        description="Planted-error experiment: plant one arithmetic error per trial into clean "
        "first-pass extractions and run the self-correction loop from there. Writes "
        "results/<YYYYmmdd-HHMMSS>_planted_<model>/ with config.json, plans.jsonl, trials.jsonl, "
        "summary.json and summary.md. Model settings come from .env.",
        epilog="First passes come from the response cache when the benchmark has run (CORD: "
        "data/cache/, vn: data/local/cache/); revision calls are cached the same way.",
    )
    p.add_argument("--subset", choices=["all", "vn", "cord"], default="all")
    p.add_argument("--ids", nargs="+", metavar="ID", help="only these record ids")
    p.add_argument("--limit", type=int, help="only the first N selected records")
    p.add_argument("--seed", type=int, default=0, help="planting seed (default 0)")
    p.add_argument(
        "--per-record",
        type=int,
        default=PER_RECORD,
        help=f"trials per record (default {PER_RECORD})",
    )
    p.add_argument(
        "--run-id", type=int, default=0, help="first-pass run_id to plant into (default 0)"
    )
    p.add_argument("--max-revisions", type=int, default=2, help="revision cap (default 2)")
    p.add_argument("--out", type=Path, default=RESULTS_DIR, help="parent results directory")
    p.add_argument(
        "--report", type=Path, metavar="DIR", help="rebuild summary in DIR, no model calls"
    )
    args = p.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be >= 1")
    if args.per_record < 1:
        p.error("--per-record must be >= 1")
    if args.max_revisions < 1:
        p.error("--max-revisions must be >= 1")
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

    from src.agent import correct_record, single_pass
    from src.llm import LLMClient

    llm = LLMConfig.from_env()

    def fns_for(client: LLMClient) -> tuple[FirstPassFn, CorrectFn]:
        def first_pass(images: list[bytes], run_id: int):
            response = single_pass(images, client, run_id)
            return response, client.last_cache_hit

        def correct(data: InvoiceData, images: list[bytes], run_id: int):
            return correct_record(data, images, client, run_id, args.max_revisions)

        return first_pass, correct

    # One client per subset: only the cache directory differs (vn answers stay local).
    by_subset = {
        s: fns_for(LLMClient(llm, cache_dir=cache_dir_for(s))) for s in {r.subset for r in records}
    }
    config = make_config(
        llm,
        records=records,
        runs=1,
        max_revisions=args.max_revisions,
        modes=["planted"],
        subset=args.subset,
    )
    config |= {
        "experiment": "planted",
        "seed": args.seed,
        "per_record": args.per_record,
        "run_id": args.run_id,
    }
    out_dir = args.out / f"{datetime.now():%Y%m%d-%H%M%S}_planted_{_slug(llm.model)}"
    print(
        f"{len(records)} records, ≤ {args.per_record} trials each → {out_dir}", file=sys.stderr
    )
    try:
        execute(out_dir, config, records, lambda gt: by_subset[gt.subset], image_loader())
    except KeyboardInterrupt:
        print(f"\nInterrupted; partial summary in {out_dir}.", file=sys.stderr)
        return 130
    print(f"Wrote {out_dir / 'summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
