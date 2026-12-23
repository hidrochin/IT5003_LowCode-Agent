"""Operational statistics over the records sink: pure functions of a list of stored records.

What an AP operations lead watches: how many invoices went straight through, how big and how old
the review and approval queues are, what the agent costs per invoice, which rules and business
checks send invoices to people, which fields people correct, and spend by vendor and month.

Definitions:
- straight-through: current status auto_approved (no person touched it);
- violations: the rules the agent left broken on extraction (extraction.validation_errors), or
  the record's current violations when it was stored without an extraction result;
- corrections: from the review log, the number of records in which a person changed each field;
- spend: sum of total_amount over records that are not rejected. The schema has no currency
  field, so sums mix currencies (VND, IDR, USD) - a known PoC limitation.
"""

from collections import Counter, defaultdict
from datetime import datetime, timezone

from pydantic import BaseModel, Field

from src.records import STATUSES, StoredRecord

UNKNOWN = "(unknown)"


class QueueStats(BaseModel):
    size: int
    oldest_age_hours: float | None = Field(description="Age of the oldest waiting record")


class CostStats(BaseModel):
    records: int = Field(description="Records with stored extraction stats")
    mean_calls: float | None
    mean_prompt_tokens: float | None
    mean_completion_tokens: float | None
    mean_latency_s: float | None


class SpendRow(BaseModel):
    key: str
    total: float
    count: int


class Stats(BaseModel):
    total: int
    by_status: dict[str, int]
    straight_through_rate: float | None = Field(description="auto_approved / total")
    review_queue: QueueStats = Field(description="needs_review records")
    approval_queue: QueueStats = Field(description="pending_approval records")
    cost: CostStats
    violations_by_rule: dict[str, int]
    business_flags: dict[str, int]
    corrections_by_field: dict[str, int]
    spend_by_vendor: list[SpendRow]
    spend_by_month: list[SpendRow]
    currency_note: str = "Sums mix currencies: the schema has no currency field."


def _parse(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def queue(records: list[StoredRecord], status: str, now: datetime) -> QueueStats:
    waiting = [r for r in records if r.status == status]
    if not waiting:
        return QueueStats(size=0, oldest_age_hours=None)
    oldest = min(_parse(r.created_at) for r in waiting)
    return QueueStats(
        size=len(waiting), oldest_age_hours=round((now - oldest).total_seconds() / 3600, 2)
    )


def cost(records: list[StoredRecord]) -> CostStats:
    stats = [r.extraction["stats"] for r in records if r.extraction and r.extraction.get("stats")]
    n = len(stats)

    def mean(key: str) -> float | None:
        return round(sum(s.get(key, 0) for s in stats) / n, 2) if n else None

    return CostStats(
        records=n,
        mean_calls=mean("calls"),
        mean_prompt_tokens=mean("prompt_tokens"),
        mean_completion_tokens=mean("completion_tokens"),
        mean_latency_s=mean("latency_s"),
    )


def violations_by_rule(records: list[StoredRecord]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for r in records:
        if r.extraction is not None:
            counts.update(v["rule"] for v in r.extraction.get("validation_errors", []))
        else:
            counts.update(v.rule for v in r.violations)
    return dict(counts.most_common())


def flag_counts(records: list[StoredRecord]) -> dict[str, int]:
    return dict(Counter(f.code for r in records for f in r.business_flags).most_common())


def corrections_by_field(records: list[StoredRecord]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for r in records:
        counts.update({f for e in r.review_log for f in e.changed})
    return dict(counts.most_common())


def spend(records: list[StoredRecord], by: str, top: int | None = None) -> list[SpendRow]:
    """Spend grouped by "vendor" (name as printed, trimmed) or "month" (YYYY-MM of the invoice
    date); rejected records and records without a total are left out."""
    totals: dict[str, float] = defaultdict(float)
    counts: Counter[str] = Counter()
    for r in records:
        if r.status == "rejected" or r.record.total_amount is None:
            continue
        if by == "vendor":
            key = (r.record.vendor_name or "").strip() or UNKNOWN
        else:
            date = r.record.invoice_date or ""
            key = date[:7] if len(date) >= 7 else UNKNOWN
        totals[key] += r.record.total_amount
        counts[key] += 1
    rows = [SpendRow(key=k, total=v, count=counts[k]) for k, v in totals.items()]
    if by == "vendor":
        rows.sort(key=lambda row: (-row.total, row.key))
    else:
        rows.sort(key=lambda row: row.key)
    return rows[:top] if top else rows


def compute(records: list[StoredRecord], now: datetime | None = None) -> Stats:
    now = now or datetime.now(timezone.utc)
    total = len(records)
    by_status = Counter(r.status for r in records)
    return Stats(
        total=total,
        by_status={s: by_status.get(s, 0) for s in STATUSES},
        straight_through_rate=round(by_status["auto_approved"] / total, 4) if total else None,
        review_queue=queue(records, "needs_review", now),
        approval_queue=queue(records, "pending_approval", now),
        cost=cost(records),
        violations_by_rule=violations_by_rule(records),
        business_flags=flag_counts(records),
        corrections_by_field=corrections_by_field(records),
        spend_by_vendor=spend(records, "vendor", top=20),
        spend_by_month=spend(records, "month"),
    )
