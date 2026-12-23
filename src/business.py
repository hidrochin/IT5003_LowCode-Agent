"""Accounts-payable business checks on an extracted invoice: deterministic, zero model calls.

The validator (src/validator.py) asks "is this record internally consistent?". These checks ask
what an AP clerk asks before paying: have we seen this invoice before, is it large enough to
need a manager, is the date plausible, do we know this vendor? Each check returns explainable
flags; `route` turns validation plus flags into a records status.

Severities:
- "review"   - a person must look at it (duplicate, future date);
- "approval" - valid, but a manager must sign off (amount at or above APPROVAL_THRESHOLD);
- "info"     - shown to the reviewer, never changes the route (new vendor, missing vendor).

Known PoC limitation: the schema has no currency field, so APPROVAL_THRESHOLD compares raw
numbers. The default (20,000,000) is meant for VND; an IDR receipt or a USD invoice is compared
on the same scale.
"""

import os
import re
from collections.abc import Iterable
from datetime import date, timedelta
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from src.schema import InvoiceData
from src.validator import confidence_score, is_valid, validate

Severity = Literal["review", "approval", "info"]
FlagCode = Literal["duplicate", "high_amount", "future_date", "new_vendor", "missing_vendor"]
Route = Literal["auto_approved", "needs_review", "pending_approval"]

# Records with this status are ignored when looking for duplicates and known vendors.
IGNORED_STATUSES: frozenset[str] = frozenset({"rejected"})

# An invoice dated tomorrow is tolerated (time zones, a vendor's clock); later is flagged.
FUTURE_DATE_TOLERANCE = timedelta(days=1)


class BusinessFlag(BaseModel):
    code: FlagCode
    severity: Severity
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class KnownRecord(Protocol):
    """What the checks need from a stored record (src.records.StoredRecord fits)."""

    id: int
    status: str
    record: InvoiceData


def approval_threshold() -> float:
    return float(os.getenv("APPROVAL_THRESHOLD", "20000000"))


def normalize_key(text: str | None) -> str | None:
    """Trim, collapse whitespace, casefold; None for missing or blank text."""
    if text is None:
        return None
    key = re.sub(r"\s+", " ", text).strip().casefold()
    return key or None


def _parse_date(value: str | None) -> date | None:
    try:
        return date.fromisoformat(value) if value else None
    except ValueError:
        return None  # a malformed date is the validator's date_format rule, not ours


# ---------------------------------------------------------------- checks


def _duplicate(inv: InvoiceData, others: list[KnownRecord]) -> BusinessFlag | None:
    """Same vendor and invoice number; without a number, same vendor, date and total."""
    vendor = normalize_key(inv.vendor_name)
    if vendor is None:
        return None
    number = normalize_key(inv.invoice_number)
    if number is not None:
        matches = [
            o.id for o in others
            if normalize_key(o.record.vendor_name) == vendor
            and normalize_key(o.record.invoice_number) == number
        ]
        basis = "vendor and invoice number"
    elif inv.invoice_date and inv.total_amount is not None:
        matches = [
            o.id for o in others
            if normalize_key(o.record.vendor_name) == vendor
            and o.record.invoice_number is None
            and o.record.invoice_date == inv.invoice_date
            and o.record.total_amount == inv.total_amount
        ]
        basis = "vendor, date and total (no invoice number)"
    else:
        return None
    if not matches:
        return None
    return BusinessFlag(
        code="duplicate",
        severity="review",
        message=f"Possible duplicate of record(s) {', '.join(map(str, matches))}: same {basis}.",
        details={"record_ids": matches, "basis": basis},
    )


def _high_amount(inv: InvoiceData, threshold: float) -> BusinessFlag | None:
    if inv.total_amount is None or inv.total_amount < threshold:
        return None
    return BusinessFlag(
        code="high_amount",
        severity="approval",
        message=f"Total {inv.total_amount:,.0f} is at or above the approval threshold "
        f"{threshold:,.0f}: a manager must approve it.",
        details={"total_amount": inv.total_amount, "threshold": threshold},
    )


def _future_date(inv: InvoiceData, today: date) -> BusinessFlag | None:
    d = _parse_date(inv.invoice_date)
    if d is None or d <= today + FUTURE_DATE_TOLERANCE:
        return None
    return BusinessFlag(
        code="future_date",
        severity="review",
        message=f"Invoice date {d.isoformat()} is in the future (today is {today.isoformat()}).",
        details={"invoice_date": d.isoformat(), "today": today.isoformat()},
    )


def _vendor(inv: InvoiceData, others: list[KnownRecord]) -> BusinessFlag | None:
    vendor = normalize_key(inv.vendor_name)
    if vendor is None:
        return BusinessFlag(
            code="missing_vendor", severity="info", message="No vendor name was extracted."
        )
    if any(normalize_key(o.record.vendor_name) == vendor for o in others):
        return None
    return BusinessFlag(
        code="new_vendor",
        severity="info",
        message=f"First invoice from vendor '{inv.vendor_name}'.",
        details={"vendor_name": inv.vendor_name},
    )


def check(
    inv: InvoiceData,
    existing: Iterable[KnownRecord] = (),
    *,
    exclude_id: int | None = None,
    threshold: float | None = None,
    today: date | None = None,
) -> list[BusinessFlag]:
    """All business flags for `inv`, compared with the stored records in `existing`.

    `exclude_id` leaves out the record itself when re-checking a stored record; rejected records
    never count. `threshold` defaults to APPROVAL_THRESHOLD, `today` to the local date.
    """
    others = [o for o in existing if o.id != exclude_id and o.status not in IGNORED_STATUSES]
    threshold = approval_threshold() if threshold is None else threshold
    today = today or date.today()
    flags = [
        _duplicate(inv, others),
        _future_date(inv, today),
        _high_amount(inv, threshold),
        _vendor(inv, others),
    ]
    return [f for f in flags if f is not None]


# ---------------------------------------------------------------- routing


def needs_approval(flags: Iterable[BusinessFlag]) -> bool:
    return any(f.severity == "approval" for f in flags)


def route(
    is_valid: bool, confidence_score: float, flags: Iterable[BusinessFlag], threshold: float
) -> Route:
    """Where a new record goes: a person reviews it if a rule or a "review" flag says so, a
    manager approves it if it only carries an "approval" flag, otherwise it is auto-approved.
    `threshold` is the confidence threshold (REVIEW_THRESHOLD), not the amount threshold."""
    flags = list(flags)
    if not (is_valid and confidence_score >= threshold):
        return "needs_review"
    if any(f.severity == "review" for f in flags):
        return "needs_review"
    if needs_approval(flags):
        return "pending_approval"
    return "auto_approved"


def route_invoice(inv: InvoiceData, flags: Iterable[BusinessFlag], threshold: float) -> Route:
    """`route` with the rules re-checked on `inv` itself (as the records sink stores them)."""
    violations = validate(inv)
    return route(is_valid(violations), confidence_score(violations), flags, threshold)


def status_after_approve(current_status: str, flags: Iterable[BusinessFlag]) -> str:
    """A reviewer's approval: a record that still needs a manager's sign-off goes to
    pending_approval; approving a pending_approval record (the manager) completes it."""
    if current_status != "pending_approval" and needs_approval(flags):
        return "pending_approval"
    return "reviewed"
