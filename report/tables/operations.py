"""Tables of the operations simulation (`scripts/ops_simulate.py`)."""

from __future__ import annotations

import re
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from report.tables.benchmark import _count
from report.tables.common import (
    FIELD_ORDER,
    Defs,
    code,
    define,
    define_rate,
    num,
    pct_frac,
    rel,
    tabularx,
    tex,
    write,
)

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
