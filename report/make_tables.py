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
import math
import re
import shutil
import sys
import textwrap
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from statistics import mean, median
from typing import Any

REPORT_DIR = Path(__file__).resolve().parent
ROOT = REPORT_DIR.parent
OUT = REPORT_DIR / "generated"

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
FIELD_ORDER = (
    "vendor_name", "invoice_number", "invoice_date", "subtotal", "discount_amount",
    "service_charge", "tax_amount", "total_amount", "line_items.description",
    "line_items.quantity", "line_items.unit_price", "line_items.amount", "line_items.count",
)  # fmt: skip

Defs = dict[str, str]


# ---------------------------------------------------------------- formatting


def tex(s: Any) -> str:
    """Escape text for LaTeX (underscores use the preamble's breakable \\_)."""
    return "".join(_TEX_ESCAPES.get(c, c) for c in str(s))


_TEX_ESCAPES = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
    "{": r"\{", "}": r"\}", "~": r"\~{}", "^": r"\^{}", "→": r"$\rightarrow$", "×": r"$\times$",
}  # fmt: skip


def code(s: str) -> str:
    return rf"\texttt{{{tex(s)}}}"


def pct(rate: float | None, digits: int = 1) -> str:
    return "n/a" if rate is None else f"{rate * 100:.{digits}f}\\%"


def frac(s: Mapping[str, Any]) -> str:
    return f"{s['numerator']}/{s['denominator']}"


def pct_frac(s: Mapping[str, Any]) -> str:
    """`94.0\\% (1041/1107)`; `n/a (0/0)` for an empty denominator."""
    return f"{pct(s['rate'])} ({frac(s)})"


def pct_std(s: Mapping[str, Any]) -> str:
    """Pooled rate, ± sample std of per-run rates (pp) when there are >= 2 runs, then counts."""
    if s.get("rate") is None:
        return f"n/a ({frac(s)})"
    std = s.get("std")
    pm = f" $\\pm$ {std * 100:.1f}" if std is not None else ""
    return f"{s['rate'] * 100:.1f}{pm}\\% ({frac(s)})"


def pp(a: float | None, b: float | None) -> str:
    if a is None or b is None:
        return "---"
    d = (b - a) * 100
    return f"{d:+.1f} pp".replace("-", "$-$") if d else "0.0 pp"


def num(x: float | None, fmt: str) -> str:
    return "---" if x is None else format(x, fmt).replace(",", "{,}")


def group_key(group: str) -> str:
    """`cord/easy` -> `cordeasy` (keys use `/` as the separator)."""
    return group.replace("/", "")


def define(defs: Defs, key: str, value: str) -> None:
    if key in defs:
        raise ValueError(f"duplicate result key {key}")
    defs[key] = value


def define_rate(defs: Defs, key: str, s: Mapping[str, Any]) -> None:
    """key -> `94.0\\%`, key/frac -> `1041/1107`, key/full -> `94.0\\% (1041/1107)`."""
    define(defs, key, pct(s["rate"]))
    define(defs, f"{key}/frac", frac(s))
    define(defs, f"{key}/full", pct_frac(s))
    define(defs, f"{key}/num", str(s["numerator"]))
    define(defs, f"{key}/den", str(s["denominator"]))


def header(cells: Sequence[str]) -> str:
    return r"\headrow " + " & ".join(rf"\hdr{{{c}}}" for c in cells) + r" \\" + "\n\\midrule"


def tabularx(spec: str, head: Sequence[str], rows: Iterable[Sequence[str]], size: str = "") -> str:
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    out = (
        f"\\begin{{tabularx}}{{\\textwidth}}{{@{{}}{spec}@{{}}}}\n{header(head)}\n{body}\n"
        "\\bottomrule\n\\end{tabularx}%\n"
    )
    return f"{{{size}%\n{out}}}%\n" if size else out


def write(name: str, content: str, sources: list[str]) -> None:
    path = OUT / f"{name}.tex"
    path.write_text(f"% generated by report/make_tables.py from {', '.join(sources)}\n"
                    "% do not edit: re-run `uv run python report/make_tables.py`\n" + content,
                    encoding="utf-8")  # fmt: skip


# ---------------------------------------------------------------- A/B benchmark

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
    gt_path = ROOT / "data" / "local" / "ground_truth_vn.json"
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


# ---------------------------------------------------------------- planted errors

OUTCOME_HEAD = ["Group", "Trials", "Cleared", "Repaired", "Collateral", "Cons.-but-wrong",
                "Unresolved", "Tokens", "Lat.\\,(s)"]  # fmt: skip


def planted_tables(label: str, run_dir: Path, summary: Mapping[str, Any], defs: Defs) -> None:
    src = [rel(run_dir)]
    meta, plan, overall = summary["meta"], summary["plan"], summary["overall"]
    define_meta(defs, label, meta, extra={"seed": meta.get("seed"),
                                          "perrecord": meta.get("per_record"),
                                          "runid": meta.get("run_id")})  # fmt: skip

    define(defs, f"{label}/plan/records", str(plan["n_records"]))
    define(defs, f"{label}/plan/clean", str(plan["status"]["ok"]))
    define_rate(defs, f"{label}/plan/cached", plan["first_pass_cached"])
    define_planted_group(defs, f"{label}/overall", overall)
    for kind in ("by_subset", "by_target", "by_mutation", "by_rules"):
        for name, g in summary[kind].items():
            define_planted_group(defs, f"{label}/{kind.removeprefix('by_')}/{name}", g)
    for t, x in plan["targets"].items():
        define(defs, f"{label}/coverage/{t}/applicable", str(x["applicable"]))
        define(defs, f"{label}/coverage/{t}/chosen", str(x["chosen"]))
        for r, n in x["skipped"].items():
            define(defs, f"{label}/coverage/{t}/skip/{r}", str(n))

    write(f"{label}_overall", planted_overall(overall), src)
    for kind in ("by_subset", "by_target", "by_mutation", "by_rules"):
        if summary[kind]:
            write(f"{label}_{kind}", planted_breakdown(summary[kind]), src)
    write(f"{label}_coverage", planted_coverage(plan), src)
    write(f"{label}_notrepaired", planted_not_repaired(summary["not_repaired"]), src)


def define_planted_group(defs: Defs, base: str, g: Mapping[str, Any]) -> None:
    define(defs, f"{base}/n", str(g["n"]))
    for k in ("cleared", "repaired", "collateral", "consistent_but_wrong"):
        define_rate(defs, f"{base}/{k.replace('_', '')}", g[k])
    define_rate(defs, f"{base}/repairedclean", g["outcomes"]["repaired"])
    define_rate(defs, f"{base}/unresolved", g["outcomes"]["unresolved"])
    for k in ("total", "accepted", "rejected", "failed"):
        define(defs, f"{base}/steps/{k}", str(g["steps"][k]))
    define(defs, f"{base}/meanrevisions", num(g["mean_revisions"], ".2f"))
    for ck, short, _, fmt in COST:
        define(defs, f"{base}/{short}", num(g["cost"][ck], fmt))
    for k, v in g["gt"].items():
        define_rate(defs, f"{base}/gt/{k.replace('_', '')}", v)


def planted_overall(g: Mapping[str, Any]) -> str:
    st, gt = g["steps"], g["gt"]
    rows = [
        ["Trials (one planted error each)", str(g["n"])],
        ["Cleared: final record breaks no rule", pct_frac(g["cleared"])],
        ["Repaired: planted field restored to its pre-plant value", pct_frac(g["repaired"])],
        ["\\quad repaired with no other field changed", pct_frac(g["outcomes"]["repaired"])],
        ["Collateral: another field differs from the pre-plant record", pct_frac(g["collateral"])],
        ["\\textbf{Consistent-but-wrong}: cleared but not repaired",
         pct_frac(g["consistent_but_wrong"])],
        ["Unresolved: still breaks a rule", pct_frac(g["outcomes"]["unresolved"])],
        ["Revision calls: accepted / rejected / failed",
         f"{st['total']}: {st['accepted']} / {st['rejected']} / {st['failed']}"],
        ["Mean revisions per trial", num(g["mean_revisions"], ".2f")],
        ["Tokens per trial (revision calls only)", num(g["cost"]["mean_total_tokens"], ",.0f")],
        ["Latency per trial, s (revision calls only)", num(g["cost"]["mean_latency_s"], ".1f")],
        [r"\midrule \multicolumn{2}{@{}l}{\emph{Field accuracy against the ground truth}}"],
        ["Clean first pass (before the plant)", pct_frac(gt["accuracy_source"])],
        ["With the planted error", pct_frac(gt["accuracy_planted"])],
        ["After the correction loop", pct_frac(gt["accuracy_final"])],
        ["\\textbf{Regression} (right before the plant, wrong after the loop)",
         pct_frac(gt["regression"])],
        ["Wrong before the plant, right after the loop", pct_frac(gt["correction"])],
    ]  # fmt: skip
    return tabularx(r"L r", ["Measure", "Value"], ([r[0]] if len(r) == 1 else r for r in rows),
                    size=r"\small")  # fmt: skip


def planted_breakdown(groups: Mapping[str, Mapping[str, Any]]) -> str:
    rows = [
        [
            code(name.replace("+", " + ")), str(g["n"]), frac(g["cleared"]), frac(g["repaired"]),
            frac(g["collateral"]), frac(g["consistent_but_wrong"]),
            frac(g["outcomes"]["unresolved"]), num(g["cost"]["mean_total_tokens"], ",.0f"),
            num(g["cost"]["mean_latency_s"], ".1f"),
        ]
        for name, g in groups.items()
    ]  # fmt: skip
    return tabularx(r"L r r r r r r r r", OUTCOME_HEAD, rows, size=r"\footnotesize")


def planted_coverage(plan: Mapping[str, Any]) -> str:
    rows = [
        [code(t), str(x["applicable"]), str(x["chosen"]), str(x["skipped"]["missing_or_zero"]),
         str(x["skipped"]["non_integer"]), str(x["skipped"]["no_violation"])]
        for t, x in plan["targets"].items()
    ]  # fmt: skip
    return tabularx(
        r"L r r r r r",
        ["Target", "Applicable", "Chosen", "Skip: missing/0", "Skip: non-integer",
         "Skip: no violation"],
        rows, size=r"\small",
    )  # fmt: skip


def _fmtn(x: Any) -> str:
    if x is None:
        return "null"
    return f"{x:.15g}" if isinstance(x, float) else str(x)


def planted_not_repaired(rows_in: Sequence[Mapping[str, Any]]) -> str:
    # Per-record values: CORD only (public); vn rows would leak private invoice contents.
    cord = [t for t in rows_in if str(t["id"]).startswith("cord_")]
    hidden = len(rows_in) - len(cord)
    rows = [
        [
            code(t["id"]), code(f"{t['target']} / {t['mutation']}"), code(t["path"]),
            f"{_fmtn(t['original'])} $\\rightarrow$ {_fmtn(t['planted'])} $\\rightarrow$ "
            f"{_fmtn(t['final'])}",
            tex(t["outcome"]).replace("\\_", " "),
            ", ".join(code(p) for p in t["collateral_paths"]) or "---",
            ", ".join(tex(s) for s in t["steps"]) or "---",
        ]
        for t in cord
    ]  # fmt: skip
    if not rows:
        rows = [[r"\multicolumn{7}{@{}l}{\emph{None.}}"]]
    out = tabularx(
        r"l l L l l L l",
        ["Record", "Target / mutation", "Path", "Original $\\rightarrow$ planted $\\rightarrow$ final",
         "Outcome", "Collateral", "Steps"],
        ([r[0]] if len(r) == 1 else r for r in rows), size=r"\footnotesize",
    )  # fmt: skip
    if hidden:
        out += f"\n{{\\footnotesize {hidden} Vietnamese trial(s) omitted (private data).}}\n"
    return out


# ---------------------------------------------------------------- operations simulation

OPS_GROUPS = {"all": "All", "cord": "CORD-v2", "synthetic": "Synthetic"}
STATUS_NAMES = {
    "auto_approved": "auto-approved",
    "needs_review": "needs review",
    "pending_approval": "pending approval",
    "reviewed": "reviewed",
    "rejected": "rejected",
}
OPS_PATHS = ("auto", "review", "manager", "review → manager")
# summary field -> (key, table row)
OPS_RATES = {
    "straight_through": ("straightthrough", "Straight-through (auto-approved)"),
    "escaped_any_field": ("escapedany", "Escaped: any labeled field wrong"),
    "escaped_critical": ("escapedcritical", "Escaped: a critical field wrong"),
    "escaped_money": ("escapedmoney", "Escaped: an amount wrong"),
    "field_errors_in_approved": ("fielderrors", "Wrong fields in approved records"),
}
OPS_COST = (
    ("calls", "calls", ".2f"),
    ("tokens", "tokens", ",.0f"),
    ("model_latency_s", "latency", ".1f"),
    ("machine_s", "machine", ".1f"),
)
CORRECTABLE = (*FIELD_ORDER[:8], "line_items")
# Scenario kind -> (name, expected route), from the table in docs/ops_simulation.md: the JSON
# (eval/ops_scenarios.json) has no expected route.
OPS_SCENARIOS = {
    "clean": ("Clean", "auto"),
    "high_amount": ("High amount", "manager"),
    "printed_line_error": ("Printed line-item error", "review → reject"),
    "printed_total_error": ("Printed grand-total error", "review → reject"),
    "duplicate": ("Re-submitted duplicate", "review → reject"),
    "future_date": ("Future date", "review → reject"),
    "no_invoice_number": ("No invoice number", "auto"),
    "degraded": ("Degraded scan", "depends on the reading"),
    "discount": ("Trade discount", "auto"),
    "degraded_high_amount": ("Degraded scan, high amount", "manager"),
}


def put(defs: Defs, key: str, value: Any, fmt: str = "") -> None:
    """Define a number; a missing one stays undefined, so the report shows a \\pending box."""
    if value is not None:
        define(defs, key, num(value, fmt))


def put_rate(defs: Defs, key: str, s: Mapping[str, Any] | None) -> None:
    """define_rate, plus key/rate as an alias of key; undefined if missing."""
    if s is not None:
        define_rate(defs, key, s)
        define(defs, f"{key}/rate", defs[key])


def ops_rate(block: Mapping[str, Any], name: str) -> dict[str, Any] | None:
    """The simulation's {n, d, rate}; the rate is recomputed, as the stored one is rounded."""
    s = block.get(name) or {}
    if s.get("n") is None or s.get("d") is None:
        return None
    return _count(s["n"], s["d"])


def ops_path(row: Mapping[str, Any]) -> str:
    return " → ".join(row.get("forms") or ["auto"])


def ops_done(rows: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Rows without an error, as in the simulation's own summary."""
    return [r for r in rows if not r.get("error") and r.get("final_status")]


def ops_unreviewed(row: Mapping[str, Any]) -> bool:
    """Approved (automatically, or by the manager only) without a human review."""
    return (row["final_status"] in ("auto_approved", "reviewed")
            and "review" not in (row.get("forms") or []))  # fmt: skip


def status_name(status: str) -> str:
    return STATUS_NAMES.get(status) or tex(status).replace("\\_", " ")


def counts_text(counts: Mapping[str, int] | None, name: Any = tex) -> str:
    return ", ".join(f"{name(k)} {n}" for k, n in (counts or {}).items()) or "---"


def ops_tables(label: str, run_dir: Path, summary: Mapping[str, Any], defs: Defs) -> None:
    src = [rel(run_dir)]
    meta, s, rows = summary.get("meta") or {}, summary["summary"] or {}, summary["rows"] or []
    for k, v in (("app", meta.get("app")), ("orderseed", meta.get("order_seed")),
                 ("started", (meta.get("started") or "")[:10] or None)):  # fmt: skip
        define(defs, f"{label}/meta/{k}", tex("---" if v is None else v))
    if meta.get("limit") or meta.get("only"):
        print(f"warning: {label} is a partial run (--limit/--only)", file=sys.stderr)

    put(defs, f"{label}/invoices", s.get("invoices"))
    if s.get("errors") is not None:
        put(defs, f"{label}/errors", len(s["errors"]))
    for g in OPS_GROUPS:
        block, base = s.get(g) or {}, f"{label}/{g}"
        put(defs, f"{base}/invoices", block.get("invoices"))
        put(defs, f"{base}/approvedunreviewed", block.get("approved_without_review"))
        for name, (key, _) in OPS_RATES.items():
            put_rate(defs, f"{base}/{key}", ops_rate(block, name))
        for which in ("first", "final"):
            define_counts(defs, f"{base}/{which}", block.get(f"{which}_status"), STATUS_NAMES)
    if s.get("paths") is not None:
        for p in dict.fromkeys([*OPS_PATHS, *s["paths"]]):
            v, base = s["paths"].get(p) or {}, f"{label}/path/{re.sub('[^a-z]', '', p)}"
            put(defs, f"{base}/invoices", v.get("invoices") or 0)
            define(defs, f"{base}/mean", num(v.get("mean_machine_s"), ".1f"))
            define(defs, f"{base}/median", num(v.get("median_machine_s"), ".1f"))
            define_counts(defs, f"{base}/final", v.get("final_status") or {}, STATUS_NAMES)
    reviewed, corrected = s.get("reviewed_invoices"), s.get("reviewed_with_corrections")
    put(defs, f"{label}/reviewed/invoices", reviewed)
    if reviewed is not None and corrected is not None:
        put_rate(defs, f"{label}/reviewed/corrected", _count(corrected, reviewed))
    define_counts(defs, f"{label}/correctedfield", s.get("reviewer_corrections_by_field"),
                  CORRECTABLE)  # fmt: skip
    for k in ("resubmitted", "flagged", "rejected", "false_flags"):
        put(defs, f"{label}/duplicates/{k.replace('_', '')}", (s.get("duplicates") or {}).get(k))
    for k, short, fmt in OPS_COST:
        put(defs, f"{label}/cost/{short}", (s.get("cost_per_invoice") or {}).get(k), fmt)

    write(f"{label}_overview", ops_overview(s), src)
    write(f"{label}_paths", ops_paths(s.get("paths") or {}), src)
    write(f"{label}_scenarios", ops_scenarios(rows), src)
    write(f"{label}_escaped", ops_escaped(rows), src)


def define_counts(
    defs: Defs, base: str, counts: Mapping[str, int] | None, known: Iterable[str]
) -> None:
    """base/<name> for every known name (0 if not counted) and any other one that occurs."""
    if counts is not None:
        for name in dict.fromkeys([*known, *counts]):
            put(defs, f"{base}/{name}", counts.get(name) or 0)


def ops_overview(s: Mapping[str, Any]) -> str:
    blocks = [s.get(g) or {} for g in OPS_GROUPS]

    def rate_row(name: str) -> list[str]:
        rates = [ops_rate(b, name) for b in blocks]
        return [OPS_RATES[name][1], *("---" if r is None else pct_frac(r) for r in rates)]

    def count_rows(field: str) -> Iterable[list[str]]:
        counts = [b.get(field) for b in blocks]
        for st in dict.fromkeys([*STATUS_NAMES, *(k for c in counts for k in c or {})]):
            if any((c or {}).get(st) for c in counts):
                yield [rf"\quad {status_name(st)}",
                       *("---" if c is None else str(c.get(st) or 0) for c in counts)]  # fmt: skip

    rows = [
        ["Invoices processed", *(num(b.get("invoices"), "") for b in blocks)],
        rate_row("straight_through"),
        [r"\midrule \multicolumn{4}{@{}l}{\emph{Status after the automatic checks}}"],
        *count_rows("first_status"),
        [r"\midrule \multicolumn{4}{@{}l}{\emph{Final status}}"],
        *count_rows("final_status"),
        [r"\midrule \multicolumn{4}{@{}l}{\emph{Errors against the ground truth}}"],
        ["Approved without a human review",
         *(num(b.get("approved_without_review"), "") for b in blocks)],
        *(rate_row(name) for name in list(OPS_RATES)[1:]),
    ]  # fmt: skip
    return tabularx("L r r r", ["Measure", *OPS_GROUPS.values()], rows, size=r"\small")


def ops_paths(paths: Mapping[str, Mapping[str, Any]]) -> str:
    order = [p for p in OPS_PATHS if p in paths] + [p for p in paths if p not in OPS_PATHS]
    rows = [
        [tex(p), num(paths[p].get("invoices"), ""),
         counts_text(paths[p].get("final_status"), status_name),
         num(paths[p].get("mean_machine_s"), ".1f"), num(paths[p].get("median_machine_s"), ".1f")]
        for p in order
    ] or [[r"\multicolumn{5}{@{}l}{\emph{None.}}"]]  # fmt: skip
    return tabularx("l r L r r", ["Path", "Invoices", "Final status", "Mean time (s)",
                                  "Median time (s)"], rows, size=r"\small")  # fmt: skip


def ops_scenarios(rows_in: Sequence[Mapping[str, Any]]) -> str:
    kinds: dict[str, list[Mapping[str, Any]]] = {}
    for r in rows_in:
        if r.get("subset") == "synthetic":
            kinds.setdefault(r.get("kind") or "unknown", []).append(r)
    rows = []
    for kind in [k for k in OPS_SCENARIOS if k in kinds] + sorted(set(kinds) - set(OPS_SCENARIOS)):
        name, expected = OPS_SCENARIOS.get(kind, (kind.replace("_", " "), "---"))
        done = ops_done(kinds[kind])
        routes = Counter(ops_path(r) for r in done)
        if len(done) < len(kinds[kind]):
            routes["error"] = len(kinds[kind]) - len(done)
        unreviewed = [r for r in done if ops_unreviewed(r)]
        rows.append([
            tex(name), str(len(kinds[kind])), tex(expected), counts_text(routes),
            counts_text(Counter(r["final_status"] for r in done), status_name),
            str(sum(len(r.get("wrong_final") or []) for r in unreviewed)) if unreviewed else "---",
        ])  # fmt: skip
    return tabularx(
        "L r L L L r",
        ["Scenario", "Inv.", "Expected route", "Observed route", "Final status", "Escaped fields"],
        rows or [[r"\multicolumn{6}{@{}l}{\emph{None.}}"]], size=r"\footnotesize",
    )  # fmt: skip


def ops_escaped(rows_in: Sequence[Mapping[str, Any]]) -> str:
    escaped = [r for r in ops_done(rows_in) if ops_unreviewed(r) and r.get("wrong_final")]
    # The batch has only public and synthetic invoices; anything else is never listed.
    shown = [r for r in escaped if r.get("subset") in ("cord", "synthetic")]
    rows = []
    for r in sorted(shown, key=lambda r: r["id"]):
        fields = Counter(re.sub(r"\[\d+\]", "", f) for f in r["wrong_final"])
        kind = r.get("kind") or "---"
        rows.append([
            code(r["id"]), "CORD receipt" if kind == "cord" else
            tex(OPS_SCENARIOS.get(kind, (kind.replace("_", " "),))[0]), tex(ops_path(r)),
            ", ".join(code(f) + (rf" $\times$ {n}" if n > 1 else "") for f, n in fields.items()),
        ])  # fmt: skip
    out = tabularx("l l l L", ["Invoice", "Kind", "Path", "Wrong fields"],
                   rows or [[r"\multicolumn{4}{@{}l}{\emph{None.}}"]], size=r"\footnotesize")  # fmt: skip
    if len(shown) < len(escaped):
        out += f"\n{{\\footnotesize {len(escaped) - len(shown)} other record(s) omitted.}}\n"
    return out


# ---------------------------------------------------------------- AP assistant

LANGUAGES = {"en": "English", "vi": "Vietnamese"}


def assistant_tables(label: str, run_dir: Path, summary: Mapping[str, Any], defs: Defs) -> None:
    """Case latency and tokens are sums over the case's turns; skipped cases are not scored."""
    results = summary["results"] or []
    scored = [r for r in results if "skipped" not in r]
    define(defs, f"{label}/meta/started", tex((summary.get("created") or "---")[:10]))
    put(defs, f"{label}/cases", len(results))
    put(defs, f"{label}/scored", len(scored))
    put(defs, f"{label}/skipped", len(results) - len(scored))
    put(defs, f"{label}/passed", sum(bool(r.get("passed")) for r in scored))
    put_rate(defs, f"{label}/passrate",
             _count(sum(bool(r.get("passed")) for r in scored), len(scored)))  # fmt: skip
    for lang in dict.fromkeys([*LANGUAGES, *(r["lang"] for r in scored if r.get("lang"))]):
        sub = [bool(r.get("passed")) for r in scored if r.get("lang") == lang]
        put_rate(defs, f"{label}/lang/{lang}", _count(sum(sub), len(sub)))
    latencies = [r["latency_s"] for r in scored if r.get("latency_s") is not None]
    if latencies:
        for name, fn in (("median", median), ("mean", mean), ("min", min), ("max", max)):
            put(defs, f"{label}/latency/{name}", fn(latencies), ".1f")
    turns = [[t.get("tokens") for t in r.get("turns") or []] for r in scored]
    per_turn = [n for ts in turns for n in ts if n is not None]
    per_case = [sum(ts) for ts in turns if ts and None not in ts]
    put(defs, f"{label}/turns", sum(len(ts) for ts in turns))
    if per_case:
        put(defs, f"{label}/tokens/case", mean(per_case), ",.0f")
    if per_turn:
        put(defs, f"{label}/tokens/turn", mean(per_turn), ",.0f")
    write(f"{label}_cases", assistant_cases(results), [rel(run_dir)])


def assistant_cases(results: Sequence[Mapping[str, Any]]) -> str:
    rows = []
    for r in results:
        calls = [c for t in r.get("turns") or [] for c in t.get("tool_calls") or []]
        outcome = "skipped" if "skipped" in r else "yes" if r.get("passed") else r"\textbf{no}"
        rows.append([
            code(r["id"]), LANGUAGES.get(r.get("lang"), tex(r.get("lang") or "---")),
            ", ".join(code(c.get("tool") or "?") for c in calls) or "---", outcome,
            num(r.get("latency_s"), ".1f"),
        ])  # fmt: skip
    return tabularx("L l L l r", ["Case", "Language", "Tools called", "Passed", "Latency (s)"],
                    rows or [[r"\multicolumn{5}{@{}l}{\emph{None.}}"]], size=r"\footnotesize")  # fmt: skip


# ---------------------------------------------------------------- shared


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


def define_meta(defs: Defs, label: str, meta: Mapping[str, Any], extra: Mapping[str, Any]) -> None:
    commit = (meta.get("git_commit") or "unknown")[:7]
    values = {
        "model": meta.get("model"),
        "host": meta.get("base_url_host"),
        "reasoning": meta.get("reasoning_effort"),
        "temperature": meta.get("temperature"),
        "maxtokens": meta.get("max_tokens"),
        "prompt": meta.get("prompt_version"),
        "commit": commit + (" (uncommitted changes)" if meta.get("git_dirty") else ""),
        "gtsha": (meta.get("ground_truth_sha256") or "none")[:12],
        "vngtsha": (meta.get("ground_truth_vn_sha256") or "none")[:12],
        "maxrev": meta.get("max_revisions"),
        "subset": meta.get("subset"),
        "started": (meta.get("started_at") or "")[:10],
        "status": meta.get("status"),
        **extra,
    }
    for k, v in values.items():
        define(defs, f"{label}/meta/{k}", tex("---" if v is None else v))


def cord_provenance(defs: Defs) -> None:
    path = ROOT / "data" / "cord_provenance.json"
    if not path.exists():
        return
    p = json.loads(path.read_text(encoding="utf-8"))
    counts: Mapping[str, int] = p["exclusion_counts"]
    eligible = p["selection"]["eligible"]
    n_excluded = sum(counts.values())
    n_eligible = sum(len(v) for v in eligible.values())
    define(defs, "data/cord/split", tex(p["split"]))
    define(defs, "data/cord/license", tex(p["license"]))
    define(defs, "data/cord/revision", tex(p["revision"][:10]))
    define(defs, "data/cord/scanned", str(n_excluded + n_eligible
                                          + len(p["selection"]["untiered_5_items_no_charges"])))
    define(defs, "data/cord/excluded", str(n_excluded))
    define(defs, "data/cord/pertier", str(p["selection"]["per_tier"]))
    for tier, ids in eligible.items():
        define(defs, f"data/cord/eligible/{tier}", str(len(ids)))
    for reason, n in counts.items():
        define(defs, f"data/cord/excluded/{reason}", str(n))
    rows = [[code(r), str(n)] for r, n in sorted(counts.items(), key=lambda x: (-x[1], x[0]))]
    rows.append([r"\textbf{Total excluded}", rf"\textbf{{{n_excluded}}}"])
    write("data_cord_exclusions", tabularx("L r", ["Exclusion reason", "Receipts"], rows,
                                           size=r"\small"), ["data/cord_provenance.json"])  # fmt: skip


# Document language of the vn subset: Vietnamese if the label contains Vietnamese letters, else
# English (export invoices). vn_016 is a bilingual Vietnamese VAT-invoice form whose labeled text
# (seller from the logo, item names) is English, so it is set by hand.
_VI_LETTERS = re.compile(
    "[ăâđêôơưạảãáàặẳẵắằậẩẫấầẹẻẽéèệểễếềịỉĩíìọỏõóòộổỗốồợởỡớờụủũúùựửữứừỵỷỹýỳ]", re.IGNORECASE
)
VN_LANGUAGE_OVERRIDES = {"vn_016": "vi"}


def vn_composition(defs: Defs) -> None:
    """Counts describing the private vn subset (no document values leave data/local/)."""
    local = ROOT / "data" / "local"
    gt_path = local / "ground_truth_vn.json"
    if not gt_path.exists():
        return
    sys.path.insert(0, str(ROOT))
    from src.schema import InvoiceData
    from src.validator import validate

    records = json.loads(gt_path.read_text(encoding="utf-8"))["records"]
    tiers = Counter(r.get("tier") or "untiered" for r in records)
    langs = Counter(
        VN_LANGUAGE_OVERRIDES.get(r["id"])
        or ("vi" if _VI_LETTERS.search(json.dumps(r["label"], ensure_ascii=False)) else "en")
        for r in records
    )
    inconsistent = sum(bool(validate(InvoiceData.model_validate(r["label"]))) for r in records)
    define(defs, "data/vn/records", str(len(records)))
    for tier in ("easy", "hard"):
        define(defs, f"data/vn/tier/{tier}", str(tiers.get(tier, 0)))
    for lang in ("vi", "en"):
        define(defs, f"data/vn/lang/{lang}", str(langs.get(lang, 0)))
    define(defs, "data/vn/items", str(sum(len(r["label"].get("line_items") or []) for r in records)))
    define(defs, "data/vn/maxitems", str(max(len(r["label"].get("line_items") or []) for r in records)))
    define(defs, "data/vn/labelinconsistent", str(inconsistent))
    imap = local / "import_map.json"
    if imap.exists():
        imported = len(json.loads(imap.read_text(encoding="utf-8"))["files"])
        define(defs, "data/vn/imported", str(imported))
        define(defs, "data/vn/dropped", str(imported - len(records)))


PROMPT_WIDTH = 92


def _wrap(text: str, width: int = PROMPT_WIDTH) -> str:
    """Hard-wrap long lines for a verbatim listing, keeping each line's indentation."""
    out = []
    for line in text.splitlines():
        indent = len(line) - len(line.lstrip(" "))
        out += textwrap.wrap(line, width, subsequent_indent=" " * (indent + 3),
                             break_long_words=True, break_on_hyphens=False) or [""]  # fmt: skip
    return "\n".join(out) + "\n"


def prompt_files(planted_dirs: Sequence[Path]) -> None:
    """The extraction prompt as sent to the model, and one real revision prompt (CORD only).

    The revision example is rebuilt from a planted trial whose plant broke `subtotal_sum`
    (preferring cord_026, the case study), so it shows how a rule flags fields.
    """
    sys.path.insert(0, str(ROOT))
    from src.prompts import EXTRACTION_PROMPT, PROMPT_VERSION, revision_prompt
    from src.schema import InvoiceData
    from src.validator import validate

    (OUT / "prompt_extraction.txt").write_text(_wrap(EXTRACTION_PROMPT), encoding="utf-8")
    define_global = [f"\\resdef{{prompt/version}}{{{tex(PROMPT_VERSION)}}}"]
    for run_dir in planted_dirs:
        plans = {}
        with (run_dir / "plans.jsonl").open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    p = json.loads(line)
                    plans[p["id"]] = p
        candidates = []
        with (run_dir / "trials.jsonl").open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    t = json.loads(line)
                    if t["id"].startswith("cord_") and t["plant"]["rules"] == ["subtotal_sum"]:
                        candidates.append(t)
        if not candidates:
            continue
        t = next((c for c in candidates if c["id"] == "cord_026"), candidates[0])
        source = InvoiceData.model_validate(plans[t["id"]]["source"])
        plant = t["plant"]
        planted = source.model_copy(deep=True)
        m = re.match(r"^line_items\[(\d+)\]\.(\w+)$", plant["path"])
        if m:
            setattr(planted.line_items[int(m[1])], m[2], plant["planted"])
        else:
            setattr(planted, plant["path"], plant["planted"])
        text = revision_prompt(planted, validate(planted))
        (OUT / "prompt_revision_example.txt").write_text(_wrap(text), encoding="utf-8")
        define_global.append(f"\\resdef{{prompt/revisionexample}}{{{tex(t['id'])}}}")
        break
    with (OUT / "results.tex").open("a", encoding="utf-8") as f:
        f.write("\n".join(define_global) + "\n")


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
    return label, p if p.is_absolute() else ROOT / p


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

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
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
    prompt_files([ROOT / s[2] for s in sources if s[1] == "planted"])
    print(f"{len(defs)} result keys, {len(list(OUT.glob('*.tex')))} files -> {rel(OUT)}")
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
