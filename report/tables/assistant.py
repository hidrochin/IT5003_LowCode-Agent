"""Table of the AP-assistant evaluation (`scripts/assistant_eval.py`)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import mean, median
from typing import Any

from report.tables.benchmark import _count
from report.tables.common import Defs, code, define, num, rel, tabularx, tex, write
from report.tables.operations import put, put_rate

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
