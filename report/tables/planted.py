"""Tables of the planted-error experiment (`eval.planted`)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from report.tables.benchmark import COST
from report.tables.common import (
    Defs,
    code,
    define,
    define_meta,
    define_rate,
    frac,
    num,
    pct_frac,
    rel,
    tabularx,
    tex,
    write,
)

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
