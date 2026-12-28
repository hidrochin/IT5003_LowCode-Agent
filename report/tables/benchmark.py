"""Tables of the A/B benchmark (`eval.evaluate`), and the comparison of several models."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from report.tables import common
from report.tables.common import (
    FIELD_ORDER,
    Defs,
    code,
    define,
    define_meta,
    define_rate,
    frac,
    group_key,
    num,
    pct,
    pct_frac,
    pct_std,
    pp,
    rel,
    tabularx,
    tex,
    write,
)

SP, SC = "single_pass", "self_correct"
ARMS = {SP: "sp", SC: "sc"}
GROUP_LABELS = {
    "all": "All (pooled)",
    "vn": "Vietnamese",
    "cord": "CORD-v2",
    "cord/easy": "CORD easy",
    "cord/hard": "CORD hard",
    "vn/easy": "VN easy",
    "vn/hard": "VN hard",
}
HEADLINE = (
    ("field_accuracy", "Field accuracy"),
    ("critical_field_accuracy", "Critical-field accuracy$^{a}$"),
    ("line_item_count_accuracy", "Line-item count accuracy"),
    ("invalid_rate", "Invalid output (any rule)"),
    ("math_invalid_rate", "Math-invalid output"),
    ("format_invalid_rate", "Format-invalid output (date)"),
    ("extraction_failures", "Extraction failures (unparseable)"),
)
METRIC_KEYS = {
    "field_accuracy": "fieldacc",
    "critical_field_accuracy": "critacc",
    "line_item_count_accuracy": "countacc",
    "invalid_rate": "invalid",
    "math_invalid_rate": "mathinvalid",
    "format_invalid_rate": "formatinvalid",
    "extraction_failures": "failures",
}
PAIRED = (
    (("correction",), "correction", "Correction success (wrong $\\rightarrow$ right)$^{b}$"),
    (("flagged", "correction"), "flaggedcorrection", "\\quad on rule-flagged fields$^{c}$"),
    (("regression",), "regression", "\\textbf{Regression (right $\\rightarrow$ wrong)}$^{b}$"),
    (("unflagged", "regression"), "unflaggedregression", "\\quad on unflagged fields$^{c}$"),
)
COST = (
    ("mean_calls", "calls", "Model calls / record", ".2f"),
    ("mean_total_tokens", "tokens", "Tokens / record", ",.0f"),
    ("mean_prompt_tokens", "prompttokens", None, ",.0f"),
    ("mean_completion_tokens", "completiontokens", None, ",.0f"),
    ("mean_latency_s", "latency", "Latency / record (s)", ".1f"),
)


def ab_tables(label: str, run_dir: Path, summary: Mapping[str, Any], defs: Defs) -> None:
    src = [rel(run_dir)]
    meta = summary["meta"]
    define_meta(defs, label, meta, extra={"runs": len(summary["run_ids"])})

    groups = summary["groups"]
    for gname, g in groups.items():
        gk = group_key(gname)
        base = f"{label}/{gk}"
        define(defs, f"{base}/records", str(g["n_records"]))
        define(defs, f"{base}/runs", str(g["n_runs"]))
        ms = g["modes"]
        stds = []
        for arm_name, arm in ARMS.items():
            if arm_name not in ms:
                continue
            m = ms[arm_name]
            for key, mk in METRIC_KEYS.items():
                define_rate(defs, f"{base}/{arm}/{mk}", m[key])
                if m[key]["std"] is not None:
                    stds.append(m[key]["std"])
            for ck, short, _, fmt in COST:
                define(defs, f"{base}/{arm}/{short}", num(m["cost"][ck], fmt))
            for f, s in m["per_field"].items():
                define_rate(defs, f"{base}/{arm}/field/{f}", s)
                if s["std"] is not None:
                    stds.append(s["std"])
            loop = m["loop"]
            define_rate(defs, f"{base}/{arm}/loop/triggered", loop["revision_triggered"])
            define_rate(defs, f"{base}/{arm}/loop/endedvalid", loop["ended_valid"])
            define_rate(defs, f"{base}/{arm}/loop/revisedendedvalid", loop["revised_ended_valid"])
            for k in ("total", "accepted", "rejected", "failed"):
                define(defs, f"{base}/{arm}/loop/steps/{k}", str(loop["steps"][k]))
            define(defs, f"{base}/{arm}/loop/meaniterations", num(loop["mean_iterations"], ".2f"))
        define(defs, f"{base}/maxstd", f"{max(stds) * 100:.1f} pp" if stds else "n/a")

        paired = g["paired"]
        if paired:
            for path, short, _ in PAIRED:
                s = paired
                for k in path:
                    s = s[k]
                define_rate(defs, f"{base}/paired/{short}", s)
            for k in ("correction", "regression"):
                define_rate(defs, f"{base}/paired/exclfailed/{k}", paired["excl_failed_baselines"][k])
            define(defs, f"{base}/paired/pairs", str(paired["n_pairs"]))
            if SP in ms and SC in ms:
                for key, mk in METRIC_KEYS.items():
                    define(defs, f"{base}/delta/{mk}",
                           pp(ms[SP][key]["rate"], ms[SC][key]["rate"]))  # fmt: skip

        write(f"{label}_{gk}_headline", ab_headline(g), src)
        write(f"{label}_{gk}_perfield", ab_per_field(g), src)
    write(f"{label}_groups", ab_groups(groups), src)

    records = run_dir / "records.jsonl"
    if records.exists():
        define_output_variation(defs, label, records)
        define_vn_errors(defs, label, records)


def ab_headline(g: Mapping[str, Any]) -> str:
    ms, paired = g["modes"], g["paired"]
    a, b = ms.get(SP), ms.get(SC)
    rows = []
    for key, name in HEADLINE:
        rows.append([name, pct_std(a[key]), pct_std(b[key]), pp(a[key]["rate"], b[key]["rate"])])
    rows.append([r"\midrule \multicolumn{4}{@{}l}{\emph{Paired: same record and run}}"])
    for path, _, name in PAIRED:
        s = paired
        for k in path:
            s = s[k]
        rows.append([name, "---", pct_std(s), "---"])
    loop = b["loop"]
    st = loop["steps"]
    rows.append([r"\midrule \multicolumn{4}{@{}l}{\emph{Correction loop}}"])
    rows.append(["Records that triggered a revision", "---", pct_std(loop["revision_triggered"]), "---"])
    rows.append(["Revision calls: accepted / rejected / failed", "---",
                 f"{st['total']}: {st['accepted']} / {st['rejected']} / {st['failed']}", "---"])  # fmt: skip
    rows.append([r"\midrule \multicolumn{4}{@{}l}{\emph{Cost (mean per record)}}"])
    for ck, _, name, fmt in COST:
        if name is None:
            continue
        x, y = a["cost"][ck], b["cost"][ck]
        delta = "---" if x is None or y is None else num(y - x, "+" + fmt)
        rows.append([name, num(x, fmt), num(y, fmt), delta])
    return tabularx(
        r"L r r r", ["Metric", "Single pass", "Self-correct", "$\\Delta$"],
        ([r[0]] if len(r) == 1 else r for r in rows), size=r"\small",
    )  # fmt: skip


def ab_per_field(g: Mapping[str, Any]) -> str:
    ms, paired = g["modes"], g["paired"]
    a, b = ms[SP]["per_field"], ms[SC]["per_field"]
    fields = [f for f in FIELD_ORDER if f in a] + sorted(set(a) - set(FIELD_ORDER))
    rows = []
    for f in fields:
        pf = (paired or {}).get("per_field", {}).get(f)
        rows.append([
            code(f), pct_frac(a[f]), pct_frac(b[f]), pp(a[f]["rate"], b[f]["rate"]),
            frac(pf["correction"]) if pf else "---", frac(pf["regression"]) if pf else "---",
        ])  # fmt: skip
    return tabularx(
        r"L r r r r r",
        ["Field", "Single pass", "Self-correct", "$\\Delta$", "Corrected", "Regressed"],
        rows, size=r"\small",
    )  # fmt: skip


def ab_groups(groups: Mapping[str, Any]) -> str:
    rows = []
    for gname, g in groups.items():
        a, b = g["modes"][SP], g["modes"][SC]
        rows.append([
            GROUP_LABELS.get(gname, tex(gname)),
            f"{g['n_records']} $\\times$ {g['n_runs']}",
            pct(a["field_accuracy"]["rate"]), pct(b["field_accuracy"]["rate"]),
            pct(a["line_item_count_accuracy"]["rate"]),
            f"{pct(a['invalid_rate']['rate'])} / {pct(b['invalid_rate']['rate'])}",
            pct(b["loop"]["revision_triggered"]["rate"]),
            pct(g["paired"]["regression"]["rate"]) if g["paired"] else "---",
            num(b["cost"]["mean_total_tokens"], ",.0f"),
            num(b["cost"]["mean_latency_s"], ".1f"),
        ])  # fmt: skip
    return tabularx(
        r"L r r r r r r r r r",
        ["Group", "Rec.\\,$\\times$\\,runs", "Acc.\\ SP", "Acc.\\ SC", "Count", "Invalid SP/SC",
         "Revised", "Regr.", "Tokens", "Lat.\\,(s)"],
        rows, size=r"\footnotesize",
    )  # fmt: skip


def define_output_variation(defs: Defs, label: str, records: Path) -> None:
    """How often the raw output of a record differs between runs (scores may still agree)."""
    outputs: dict[tuple[str, str], set[str]] = {}
    scores: dict[tuple[str, str], set[str]] = {}
    subsets: dict[str, str] = {}
    with records.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            k = (r["id"], r["mode"])
            subsets[r["id"]] = r.get("subset") or "all"
            data = (r.get("response") or {}).get("data")
            outputs.setdefault(k, set()).add(json.dumps(data, sort_keys=True))
            scores.setdefault(k, set()).add(json.dumps(r["scores"], sort_keys=True))
    sp_keys = [k for k in outputs if k[1] == SP]
    define(defs, f"{label}/variation/records", str(len(sp_keys)))
    define(defs, f"{label}/variation/outputdiffers",
           str(sum(len(outputs[k]) > 1 for k in sp_keys)))  # fmt: skip
    define(defs, f"{label}/variation/scorediffers",
           str(sum(len(scores[k]) > 1 for k in sp_keys)))  # fmt: skip
    for subset in sorted(set(subsets.values())):
        keys = [k for k in sp_keys if subsets[k[0]] == subset]
        define(defs, f"{label}/variation/{subset}/records", str(len(keys)))
        define(defs, f"{label}/variation/{subset}/outputdiffers",
               str(sum(len(outputs[k]) > 1 for k in keys)))  # fmt: skip
        define(defs, f"{label}/variation/{subset}/scorediffers",
               str(sum(len(scores[k]) > 1 for k in keys)))  # fmt: skip


# A wrong amount within 1% of the label times a power of ten (other than 1) is read as a
# number-format confusion: a thousands separator taken for a decimal point, or the reverse.
SCALE_TOLERANCE = 0.01
CRITICAL = ("invoice_number", "invoice_date", "total_amount")


def _scale_error(pred: float | None, label: float | None) -> bool:
    if not pred or not label or (pred < 0) != (label < 0):
        return False
    k = round(math.log10(pred / label))
    return k != 0 and abs(pred / (label * 10**k) - 1) <= SCALE_TOLERANCE


def _count(num_: int, den: int) -> dict[str, Any]:
    return {"rate": num_ / den if den else None, "numerator": num_, "denominator": den}


def define_vn_errors(defs: Defs, label: str, records: Path) -> None:
    """Aggregate classification of the self-correct arm's vn errors (counts only; private data).

    Needs the local vn ground truth for the scale check; record-runs are the unit, as in the
    headline tables. Keys: <label>/vnerr/...
    """
    gt_path = common.ROOT / "data" / "local" / "ground_truth_vn.json"
    if not gt_path.exists():
        return
    gt = {r["id"]: r["label"] for r in json.loads(gt_path.read_text(encoding="utf-8"))["records"]}
    rows = []
    with records.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r["mode"] == SC and r.get("subset") == "vn" and r.get("response"):
                    rows.append(r)
    if not rows:
        return
    n = len(rows)
    valid = [r for r in rows if r["response"]["is_valid"]]
    total_wrong = [r for r in rows if r["scores"].get("total_amount") is False]
    scale = [r for r in total_wrong
             if _scale_error(r["response"]["data"].get("total_amount"), gt[r["id"]].get("total_amount"))]  # fmt: skip
    crit_wrong_valid = [r for r in valid if any(r["scores"].get(c) is False for c in CRITICAL)]
    base = f"{label}/vnerr"
    define_rate(defs, f"{base}/valid", _count(len(valid), n))
    define_rate(defs, f"{base}/totalwrong", _count(len(total_wrong), n))
    define_rate(defs, f"{base}/totalwrongvalid",
                _count(sum(r["response"]["is_valid"] for r in total_wrong), len(total_wrong)))  # fmt: skip
    define_rate(defs, f"{base}/totalscale", _count(len(scale), len(total_wrong)))
    define_rate(defs, f"{base}/totalscalevalid",
                _count(sum(r["response"]["is_valid"] for r in scale), len(scale)))  # fmt: skip
    define_rate(defs, f"{base}/critwrongvalid", _count(len(crit_wrong_valid), len(valid)))
    define(defs, f"{base}/records", str(len({r['id'] for r in rows})))
    define(defs, f"{base}/totalwrongrecords", str(len({r['id'] for r in total_wrong})))
    define(defs, f"{base}/totalscalerecords", str(len({r['id'] for r in scale})))


# rows of the model comparison: (title, key suffix) or a sub-heading
COMPARISON = (
    ("E1: natural A/B benchmark", None),
    ("Field accuracy, single pass", "{ab}/sp/fieldacc"),
    ("Field accuracy, self-correct", "{ab}/sc/fieldacc"),
    ("Total amount, single pass", "{ab}/sp/field/total_amount"),
    ("Line-item count, single pass", "{ab}/sp/countacc"),
    ("Breaks a rule, single pass", "{ab}/sp/invalid"),
    ("Breaks a rule, self-correct", "{ab}/sc/invalid"),
    ("Records that triggered a revision", "{ab}/sc/loop/triggered"),
    ("Wrong values corrected", "{ab}/paired/correction/frac"),
    ("Right values broken", "{ab}/paired/regression/frac"),
    ("Seconds / record, single pass", "{ab}/sp/latency"),
    ("Seconds / record, self-correct", "{ab}/sc/latency"),
    ("E2: planted errors", None),
    ("Planted value restored", "{pl}/repaired/frac"),
    ("Consistent but wrong", "{pl}/consistentbutwrong/frac"),
)


def model_comparison(models: Sequence[tuple[str, str]], defs: Mapping[str, str]) -> str:
    """Models side by side on each subset. `models` holds (label, model name) of the A/B runs; the
    planted run of a model is the one labelled `<label>pl`. A missing number shows as a dash."""
    columns = [(s, label) for s in ("cord", "vn") for label, _ in models]
    names = dict(models)
    head = ["Measure"] + [
        f"{'CORD' if s == 'cord' else 'Vietn.'} {tex(re.split(r'[-:]', names[label])[0])}"
        for s, label in columns
    ]
    rows = []
    for title, key in COMPARISON:
        if key is None:
            rule = r"\midrule " if rows else ""
            rows.append([rf"{rule}\multicolumn{{{len(head)}}}{{@{{}}l}}{{\emph{{{title}}}}}"])
            continue
        rows.append([title] + [
            defs.get(key.format(ab=f"{label}/{s}", pl=f"{label}pl/subset/{s}"), "---")
            for s, label in columns
        ])  # fmt: skip
    return tabularx("L" + " r" * len(columns), head, rows, size=r"\footnotesize")
