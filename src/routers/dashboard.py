"""Operations dashboard: GET /dashboard, one server-rendered HTML page for an AP operations lead.

Everything on it comes from `stats.compute(store.list())` (the same numbers as GET /stats) plus
the most recent records. No build step and no external scripts: charts are plain HTML bars,
values are printed next to them, and a <meta refresh> reloads the page every `refresh` seconds.
Kept out of the OpenAPI schema so Dify's Custom Tool import does not offer it as a tool.
"""

import re
from datetime import datetime, timezone
from html import escape
from typing import Annotated

from fastapi import APIRouter, Query
from fastapi.responses import HTMLResponse

from src import stats
from src.deps import StoreDep
from src.records import StoredRecord

router = APIRouter(tags=["operations"])

RECENT_ROWS = 20
TOP_VENDORS = 10
MAX_MONTHS = 12

# status -> (label, icon, status-palette role). Icon + label always travel with the colour.
STATUS_STYLE: dict[str, tuple[str, str, str]] = {
    "auto_approved": ("Auto-approved", "✓", "good"),
    "reviewed": ("Reviewed", "✓", "good"),
    "needs_review": ("Needs review", "!", "warning"),
    "pending_approval": ("Pending approval", "◷", "serious"),
    "rejected": ("Rejected", "✕", "critical"),
}

RULE_LABELS = {
    "mandatory": "Mandatory total",
    "date_format": "Date format",
    "line_item_math": "Line-item math",
    "subtotal_sum": "Items sum to subtotal",
    "grand_total": "Subtotal to grand total",
}

FLAG_LABELS = {
    "duplicate": "Possible duplicate",
    "high_amount": "High amount (manager)",
    "future_date": "Future date",
    "new_vendor": "New vendor",
    "missing_vendor": "Missing vendor",
}


# ---------------------------------------------------------------- formatting


def _money(value: float | None) -> str:
    if value is None:
        return "–"
    return f"{value:,.0f}" if float(value).is_integer() else f"{value:,.2f}"


def _num(value: float | None, digits: int = 1, unit: str = "") -> str:
    return "–" if value is None else f"{value:,.{digits}f}{unit}"


def _age(hours: float | None) -> str:
    if hours is None:
        return "–"
    if hours < 1:
        return f"{hours * 60:.0f} min"
    if hours < 48:
        return f"{hours:.1f} h"
    return f"{hours / 24:.1f} d"


def _badge(status: str) -> str:
    label, icon, role = STATUS_STYLE.get(status, (status, "•", "muted"))
    return (
        f'<span class="badge"><span class="dot {role}" aria-hidden="true">{icon}</span>'
        f"{escape(label)}</span>"
    )


# ---------------------------------------------------------------- components


def _tile(label: str, value: str, sub: str = "") -> str:
    sub_html = f'<div class="tile-sub">{sub}</div>' if sub else ""
    return (
        f'<div class="tile"><div class="tile-label">{escape(label)}</div>'
        f'<div class="tile-value">{value}</div>{sub_html}</div>'
    )


def _bars(rows: list[tuple[str, float, str]], empty: str, lead: str = "") -> str:
    """Horizontal bar list: (label html, value, value text). One series, one hue; the value is
    printed at the end of every row, so the list doubles as its own table view."""
    if not rows:
        return f'<p class="empty">{escape(empty)}</p>'
    peak = max(v for _, v, _ in rows) or 1
    items = []
    for label, value, text in rows:
        pct = max(0.0, value / peak * 100)
        items.append(
            f'<li title="{escape(_strip(label))}: {escape(text)}">'
            f'<span class="bar-label">{label}</span>'
            f'<span class="bar-track"><span class="bar" style="width:{pct:.1f}%"></span></span>'
            f'<span class="bar-value">{escape(text)}</span></li>'
        )
    return f'{lead}<ul class="bars">{"".join(items)}</ul>'


def _strip(label_html: str) -> str:
    """Plain text of a label for the hover title (labels are escaped text or one badge)."""
    return re.sub(r"<[^>]+>", "", label_html).replace("&amp;", "&").strip()


def _card(title: str, body: str, note: str = "", wide: bool = False) -> str:
    note_html = f'<p class="card-note">{note}</p>' if note else ""
    cls = "card wide" if wide else "card"
    return f'<section class="{cls}"><h2>{escape(title)}</h2>{note_html}{body}</section>'


def _counts(counts: dict[str, int], labels: dict[str, str], empty: str, unit: str) -> str:
    rows = [
        (escape(labels.get(k, k)), v, f"{v} {unit if v == 1 else unit + 's'}")
        for k, v in counts.items()
    ]
    return _bars(rows, empty)


def _recent_table(records: list[StoredRecord]) -> str:
    if not records:
        return '<p class="empty">No invoices yet.</p>'
    rows = []
    for r in records:
        flags = "".join(
            f'<span class="chip {escape(f.severity)}">{escape(FLAG_LABELS.get(f.code, f.code))}</span>'
            for f in r.business_flags
        ) or '<span class="muted">–</span>'
        rows.append(
            "<tr>"
            f'<td class="num"><a href="/records/{r.id}">#{r.id}</a></td>'
            f'<td class="nowrap">{escape(r.created_at[:16].replace("T", " "))}</td>'
            f"<td>{escape(r.record.vendor_name or '(unknown)')}</td>"
            f'<td class="num">{_money(r.record.total_amount)}</td>'
            f"<td>{_badge(r.status)}</td>"
            f'<td class="chips">{flags}</td>'
            "</tr>"
        )
    return (
        '<div class="table-wrap"><table><thead><tr><th class="num">Record</th>'
        "<th>Created (UTC)</th><th>Vendor</th><th class=\"num\">Total</th><th>Status</th>"
        f"<th>Business flags</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


# ---------------------------------------------------------------- page


def render(records: list[StoredRecord], refresh: int = 30, now: datetime | None = None) -> str:
    now = now or datetime.now(timezone.utc)
    s = stats.compute(records, now=now)
    generated = now.strftime("%Y-%m-%d %H:%M UTC")
    meta_refresh = f'<meta http-equiv="refresh" content="{refresh}">' if refresh > 0 else ""

    if s.total == 0:
        body = (
            '<section class="card wide empty-state"><h2>No invoices processed yet</h2>'
            "<p>Run the <b>Invoice Extraction Agent</b> workflow in Dify, or "
            "<code>POST /records</code>, and this page fills in. It refreshes on its own.</p>"
            "</section>"
        )
        return _page(body, generated, meta_refresh)

    st_rate = "–" if s.straight_through_rate is None else f"{s.straight_through_rate:.0%}"
    c = s.cost
    tokens = (
        None if c.mean_prompt_tokens is None
        else c.mean_prompt_tokens + (c.mean_completion_tokens or 0)
    )
    tiles = "".join([
        _tile("Invoices processed", f"{s.total:,}"),
        _tile("Straight-through", st_rate, f"{s.by_status['auto_approved']} auto-approved"),
        _tile("Review queue", f"{s.review_queue.size}",
              f"oldest {_age(s.review_queue.oldest_age_hours)}"),
        _tile("Approval queue", f"{s.approval_queue.size}",
              f"oldest {_age(s.approval_queue.oldest_age_hours)}"),
        _tile("Rejected", f"{s.by_status['rejected']}"),
        _tile("Model cost / invoice", _num(c.mean_latency_s, 1, " s"),
              f"{_num(c.mean_calls, 2)} calls · {_num(tokens, 0)} tokens"),
    ])

    status_rows = [
        (_badge(k), v, f"{v} ({v / s.total:.0%})") for k, v in s.by_status.items()
    ]
    vendors = s.spend_by_vendor[:TOP_VENDORS]
    vendor_rows = [
        (escape(v.key), v.total, f"{_money(v.total)} · {v.count}") for v in vendors
    ]
    months = sorted(s.spend_by_month, key=lambda m: m.key, reverse=True)
    month_rows = [(escape(m.key), m.total, f"{_money(m.total)} · {m.count}")
                  for m in months[:MAX_MONTHS]]
    older = len(months) - MAX_MONTHS
    currency = escape(s.currency_note)

    cards = "".join([
        _card("Status", _bars(status_rows, "No invoices.")),
        _card(
            "Rules broken on extraction",
            _counts(s.violations_by_rule, RULE_LABELS, "No rule violations.", "invoice"),
            "Rules the agent could not fix itself; these invoices go to review.",
        ),
        _card(
            "Business flags",
            _counts(s.business_flags, FLAG_LABELS, "No business flags.", "invoice"),
            "Duplicate and future date send to review; high amount to a manager.",
        ),
        _card(
            "Fields corrected by people",
            _counts(s.corrections_by_field, {}, "No human corrections yet.", "invoice"),
            "Where the model still needs humans (from the review log).",
        ),
        _card(
            f"Spend by vendor (top {TOP_VENDORS})",
            _bars(vendor_rows, "No spend yet."),
            f"Total · invoices. {currency}",
        ),
        _card(
            "Spend by invoice month",
            _bars(month_rows, "No dated invoices.")
            + (f'<p class="card-note">… and {older} older month(s).</p>' if older > 0 else ""),
            f"Most recent first; total · invoices. {currency}",
        ),
    ])
    recent = sorted(records, key=lambda r: r.id, reverse=True)[:RECENT_ROWS]
    body = (
        f'<section class="tiles">{tiles}</section>'
        f'<div class="grid">{cards}</div>'
        + _card(f"Recent activity (last {len(recent)})", _recent_table(recent), wide=True)
    )
    return _page(body, generated, meta_refresh)


def _page(body: str, generated: str, meta_refresh: str) -> str:
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
{meta_refresh}<title>Invoice Operations</title>
<style>{CSS}</style></head>
<body><main>
<header><div><h1>Invoice Operations</h1>
<p class="subtitle">Rule-guided extraction agent · accounts payable intake</p></div>
<p class="generated">Updated {escape(generated)} · <a href="/stats">/stats</a> ·
<a href="/records.csv">CSV</a></p></header>
{body}
</main></body></html>"""


CSS = """
:root {
  color-scheme: light;
  --page: #f9f9f7; --surface: #fcfcfb; --ink: #0b0b0b; --ink-2: #52514e; --muted: #898781;
  --grid: #e1e0d9; --axis: #c3c2b7; --border: rgba(11,11,11,0.10); --bar: #2a78d6;
  --link: #256abf;
  --good: #0ca30c; --warning: #fab219; --serious: #ec835a; --critical: #d03b3b;
  --chip-review: #fdf1d6; --chip-approval: #fbe3d8; --chip-info: #eeede9;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --page: #0d0d0d; --surface: #1a1a19; --ink: #f0efec; --ink-2: #c3c2b7;
    --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,0.10); --bar: #3987e5;
    --link: #86b6ef;
    --chip-review: #3a3016; --chip-approval: #3b2418; --chip-info: #2c2c2a;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --page: #0d0d0d; --surface: #1a1a19; --ink: #f0efec; --ink-2: #c3c2b7;
  --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,0.10); --bar: #3987e5;
  --link: #86b6ef;
  --chip-review: #3a3016; --chip-approval: #3b2418; --chip-info: #2c2c2a;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink);
  font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1200px; margin: 0 auto; padding: 24px 16px 40px; }
a { color: var(--link); }
header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end;
  gap: 8px 24px; margin-bottom: 20px; }
h1 { font-size: 22px; margin: 0; }
.subtitle, .generated { margin: 2px 0 0; color: var(--ink-2); }
.generated { font-size: 12px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px;
  margin-bottom: 16px; }
.tile, .card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; }
.tile { padding: 14px 16px; }
.tile-label { color: var(--ink-2); font-size: 12px; }
.tile-value { font-size: 28px; font-weight: 600; margin-top: 2px; }
.tile-sub { color: var(--muted); font-size: 12px; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 16px;
  margin-bottom: 16px; }
.card { padding: 16px; min-width: 0; }
.card h2 { font-size: 15px; margin: 0 0 4px; }
.card-note { color: var(--muted); font-size: 12px; margin: 0 0 10px; }
.empty { color: var(--muted); margin: 8px 0; }
.empty-state p { color: var(--ink-2); }
.bars { list-style: none; margin: 8px 0 0; padding: 0; display: grid;
  grid-template-columns: fit-content(55%) minmax(48px, 1fr) auto; column-gap: 10px; }
.bars li { display: grid; grid-column: 1 / -1; grid-template-columns: subgrid;
  align-items: center; padding: 4px; border-radius: 6px; }
.bars li:hover { background: var(--chip-info); }
.bar-label { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.bar-track { height: 10px; border-left: 1px solid var(--axis); }
.bar { display: block; height: 10px; min-width: 2px; background: var(--bar);
  border-radius: 0 4px 4px 0; }
.bar-value { color: var(--ink-2); font-variant-numeric: tabular-nums; white-space: nowrap;
  font-size: 12px; }
.badge { display: inline-flex; align-items: center; gap: 6px; white-space: nowrap; }
.dot { display: inline-grid; place-items: center; width: 16px; height: 16px; border-radius: 50%;
  font-size: 10px; font-weight: 700; color: #fff; flex: none; }
.dot.good { background: var(--good); } .dot.critical { background: var(--critical); }
.dot.serious { background: var(--serious); }
.dot.warning { background: var(--warning); color: #0b0b0b; }
.dot.muted { background: var(--muted); }
.table-wrap { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; margin-top: 8px; }
th, td { text-align: left; padding: 7px 8px; border-bottom: 1px solid var(--grid);
  vertical-align: top; }
th { color: var(--ink-2); font-weight: 600; font-size: 12px; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.chips { display: flex; flex-wrap: wrap; gap: 4px; }
.chip { font-size: 11px; padding: 1px 7px; border-radius: 9px; white-space: nowrap;
  background: var(--chip-info); color: var(--ink); }
.chip.review { background: var(--chip-review); } .chip.approval { background: var(--chip-approval); }
.muted { color: var(--muted); }
.nowrap { white-space: nowrap; }
code { font-size: 12px; }
@media (max-width: 520px) {
  .grid { grid-template-columns: 1fr; }
  .bars { grid-template-columns: fit-content(48%) minmax(32px, 1fr) auto; }
  .tile-value { font-size: 24px; }
}
"""


@router.get("/dashboard", response_class=HTMLResponse, include_in_schema=False)
def dashboard(
    store: StoreDep,
    refresh: Annotated[int, Query(ge=0, le=3600, description="Reload every N s; 0 = off")] = 30,
) -> HTMLResponse:
    return HTMLResponse(render(store.list(), refresh=refresh))
