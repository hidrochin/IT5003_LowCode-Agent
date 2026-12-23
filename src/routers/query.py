"""Read-only query tools for the AP Assistant agent (Dify Agent app, Custom Tool).

Designed for a tool-calling LLM, not for a UI: few operations, flat optional parameters, short
descriptions that say when to use each one, and compact answers (ids, codes, messages) so a small
local model can read them. Approving or rejecting goes through the existing
`PATCH /records/{id}` (review_record); the assistant's instructions make it ask the user first.

Every answer carries `today`, so the model can resolve "this month" without knowing the date.
"""

from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Path, Query
from pydantic import BaseModel, Field

from src.business import FlagCode, normalize_key
from src.deps import StoreDep
from src.records import Status, StoredRecord
from src.stats import UNKNOWN

router = APIRouter(prefix="/query", tags=["assistant"])

CURRENCY_NOTE = "Totals mix currencies (VND, IDR, USD): the records have no currency field."
WAITING: tuple[str, ...] = ("needs_review", "pending_approval")

# Dify's Custom Tool parser drops enums of optional parameters, so the values go in the text.
STATUS_HELP = (
    "Only this status: auto_approved, needs_review (waiting for a reviewer), pending_approval "
    "(waiting for a manager), reviewed (approved by a person) or rejected"
)
FLAG_HELP = (
    "Only records with this business flag: duplicate (possible duplicate invoice), high_amount "
    "(needs a manager), future_date, new_vendor or missing_vendor"
)


def _today() -> str:
    return date.today().isoformat()


class RecordRow(BaseModel):
    """One invoice in a list: enough to name it and to say why it is where it is."""

    id: int
    status: Status
    vendor: str | None
    invoice_number: str | None
    invoice_date: str | None
    total: float | None
    flags: list[str] = Field(description="Business flag codes, e.g. duplicate, high_amount")
    broken_rules: list[str] = Field(description="Validation rules the record breaks")


def _row(r: StoredRecord) -> RecordRow:
    return RecordRow(
        id=r.id,
        status=r.status,
        vendor=r.record.vendor_name,
        invoice_number=r.record.invoice_number,
        invoice_date=r.record.invoice_date,
        total=r.record.total_amount,
        flags=[f.code for f in r.business_flags],
        broken_rules=[v.rule for v in r.violations],
    )


def _hours_since(ts: str, now: datetime) -> float:
    dt = datetime.fromisoformat(ts)
    dt = dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    return round((now - dt).total_seconds() / 3600, 1)


# ---------------------------------------------------------------- search_records


class SearchOut(BaseModel):
    today: str
    matched: int = Field(description="How many records match (rows holds at most `limit`)")
    rows: list[RecordRow]


@router.get(
    "/records",
    response_model=SearchOut,
    operation_id="search_records",
    summary="Find stored invoices by status, vendor, date, amount or flag",
    description="Use to list or find invoices. All parameters are optional and combine with "
    "AND. Returns compact rows (id, status, vendor, number, date, total, flag codes, broken "
    "rules), newest first. For one invoice's details use record_summary.",
)
def search_records(
    store: StoreDep,
    status: Annotated[Status | None, Query(description=STATUS_HELP)] = None,
    vendor: Annotated[
        str | None, Query(description="Part of the vendor name, case-insensitive")
    ] = None,
    date_from: Annotated[
        str | None, Query(description="Invoice date on or after, YYYY-MM-DD")
    ] = None,
    date_to: Annotated[
        str | None, Query(description="Invoice date on or before, YYYY-MM-DD")
    ] = None,
    min_total: Annotated[float | None, Query(description="Total at least this")] = None,
    max_total: Annotated[float | None, Query(description="Total at most this")] = None,
    flag: Annotated[FlagCode | None, Query(description=FLAG_HELP)] = None,
    limit: Annotated[int, Query(ge=1, le=100, description="Maximum rows (default 20)")] = 20,
) -> SearchOut:
    needle = normalize_key(vendor)
    rows = []
    for r in store.list(status):
        inv = r.record
        if needle and needle not in (normalize_key(inv.vendor_name) or ""):
            continue
        if date_from and not (inv.invoice_date and inv.invoice_date >= date_from):
            continue
        if date_to and not (inv.invoice_date and inv.invoice_date <= date_to):
            continue
        total = inv.total_amount
        if min_total is not None and not (total is not None and total >= min_total):
            continue
        if max_total is not None and not (total is not None and total <= max_total):
            continue
        if flag and not any(f.code == flag for f in r.business_flags):
            continue
        rows.append(r)
    rows.reverse()  # newest first
    return SearchOut(today=_today(), matched=len(rows), rows=[_row(r) for r in rows[:limit]])


# ---------------------------------------------------------------- record_summary


class ItemLine(BaseModel):
    description: str | None
    quantity: float | None
    unit_price: float | None
    amount: float | None


class LogLine(BaseModel):
    at: str
    actor: str | None
    action: str
    status_change: str = Field(description="from -> to")
    changed_fields: list[str]
    note: str | None


class RecordSummary(BaseModel):
    today: str
    id: int
    status: Status
    source: str | None
    created_at: str
    vendor: str | None
    invoice_number: str | None
    invoice_date: str | None
    subtotal: float | None
    discount: float | None
    service_charge: float | None
    tax: float | None
    total: float | None
    line_item_count: int
    line_items: list[ItemLine] = Field(description="At most the first 10 items")
    confidence_score: float
    problems: list[str] = Field(description="Broken validation rules, as messages")
    flags: list[str] = Field(description="Business check messages (duplicate, high amount, ...)")
    history: list[LogLine] = Field(description="Review log, oldest first")
    allowed_actions: list[str] = Field(
        description="What review_record may do next with this record (approve, reject, edit)"
    )


@router.get(
    "/records/{record_id}",
    response_model=RecordSummary,
    operation_id="record_summary",
    summary="Details of one stored invoice",
    description="Use when the user names an invoice by its id (record number). Returns its "
    "fields, first line items, broken rules, business-check messages, review history and the "
    "actions still allowed.",
)
def record_summary(
    record_id: Annotated[int, Path(description="The record id, e.g. 12 for 'invoice 12'")],
    store: StoreDep,
) -> RecordSummary:
    r = store.get(record_id)
    if r is None:
        raise HTTPException(404, f"Record {record_id} not found")
    inv = r.record
    if r.status in WAITING:
        allowed = ["approve", "reject", "edit"]
    elif r.status == "rejected":
        allowed = ["edit"]
    else:
        allowed = ["reject", "edit"]
    return RecordSummary(
        today=_today(),
        id=r.id,
        status=r.status,
        source=r.source,
        created_at=r.created_at,
        vendor=inv.vendor_name,
        invoice_number=inv.invoice_number,
        invoice_date=inv.invoice_date,
        subtotal=inv.subtotal,
        discount=inv.discount_amount,
        service_charge=inv.service_charge,
        tax=inv.tax_amount,
        total=inv.total_amount,
        line_item_count=len(inv.line_items),
        line_items=[ItemLine(**it.model_dump()) for it in inv.line_items[:10]],
        confidence_score=r.confidence_score,
        problems=[v.message for v in r.violations],
        flags=[f.message for f in r.business_flags],
        history=[
            LogLine(
                at=e.at, actor=e.actor, action=e.action,
                status_change=f"{e.from_status} -> {e.to_status}",
                changed_fields=list(e.changed), note=e.note,
            )
            for e in r.review_log
        ],
        allowed_actions=allowed,
    )


# ---------------------------------------------------------------- spend_summary


class SpendGroup(BaseModel):
    key: str
    total: float
    count: int


class SpendOut(BaseModel):
    today: str
    group_by: str
    groups: list[SpendGroup]
    grand_total: float
    count: int
    note: str = CURRENCY_NOTE


@router.get(
    "/spend",
    response_model=SpendOut,
    operation_id="spend_summary",
    summary="Spend totals grouped by vendor, month or status",
    description="Use for 'how much did we spend' questions. Sums total_amount of the matching "
    "invoices (rejected invoices are left out unless status=rejected). Month is the invoice "
    "date's YYYY-MM.",
)
def spend_summary(
    store: StoreDep,
    group_by: Annotated[
        Literal["vendor", "month", "status"], Query(description="vendor, month or status")
    ] = "vendor",
    status: Annotated[Status | None, Query(description=STATUS_HELP)] = None,
    month: Annotated[
        str | None,
        Query(description="Only invoices dated in this month: YYYY-MM, this_month or last_month"),
    ] = None,
    vendor: Annotated[
        str | None, Query(description="Part of the vendor name, case-insensitive")
    ] = None,
    top: Annotated[int, Query(ge=1, le=50, description="Maximum groups (default 10)")] = 10,
) -> SpendOut:
    # a small model doesn't know today's date: let it say "this month" literally
    first = date.today().replace(day=1)
    month = {
        "this_month": first.strftime("%Y-%m"),
        "last_month": (first - timedelta(days=1)).strftime("%Y-%m"),
    }.get(month or "", month)
    needle = normalize_key(vendor)
    totals: dict[str, float] = defaultdict(float)
    counts: Counter[str] = Counter()
    for r in store.list(status):
        inv = r.record
        if status is None and r.status == "rejected":
            continue
        if inv.total_amount is None:
            continue
        if month and not (inv.invoice_date or "").startswith(month):
            continue
        if needle and needle not in (normalize_key(inv.vendor_name) or ""):
            continue
        if group_by == "vendor":
            key = (inv.vendor_name or "").strip() or UNKNOWN
        elif group_by == "month":
            key = (inv.invoice_date or "")[:7] or UNKNOWN
        else:
            key = r.status
        totals[key] += inv.total_amount
        counts[key] += 1
    groups = [SpendGroup(key=k, total=v, count=counts[k]) for k, v in totals.items()]
    if group_by == "month":
        groups.sort(key=lambda g: g.key)
    else:
        groups.sort(key=lambda g: (-g.total, g.key))
    return SpendOut(
        today=_today(),
        group_by=group_by,
        groups=groups[:top],
        grand_total=sum(totals.values()),
        count=sum(counts.values()),
    )


# ---------------------------------------------------------------- queue_overview


class WaitingItem(RecordRow):
    waiting_hours: float
    reasons: list[str] = Field(description="Why it waits: broken rules and business-check messages")


class QueueOut(BaseModel):
    today: str
    counts: dict[str, int] = Field(description="Number of records per status")
    needs_review: list[WaitingItem] = Field(description="Oldest first, at most `limit`")
    pending_approval: list[WaitingItem] = Field(description="Oldest first, at most `limit`")


@router.get(
    "/queues",
    response_model=QueueOut,
    operation_id="queue_overview",
    summary="What is waiting for a person: review and manager-approval queues",
    description="Use for 'what needs my attention / what is waiting' questions. Returns the "
    "number of records per status and the oldest records waiting for review (needs_review) "
    "and for a manager's approval (pending_approval), with the reasons.",
)
def queue_overview(
    store: StoreDep,
    limit: Annotated[int, Query(ge=1, le=50, description="Items per queue (default 5)")] = 5,
) -> QueueOut:
    records = store.list()
    now = datetime.now(timezone.utc)
    counts = Counter(r.status for r in records)

    def waiting(status: str) -> list[WaitingItem]:
        items = sorted((r for r in records if r.status == status), key=lambda r: r.created_at)
        return [
            WaitingItem(
                **_row(r).model_dump(),
                waiting_hours=_hours_since(r.created_at, now),
                reasons=[v.message for v in r.violations]
                + [f.message for f in r.business_flags if f.severity != "info"],
            )
            for r in items[:limit]
        ]

    return QueueOut(
        today=_today(),
        counts={s: counts.get(s, 0) for s in ("auto_approved", *WAITING, "reviewed", "rejected")},
        needs_review=waiting("needs_review"),
        pending_approval=waiting("pending_approval"),
    )
