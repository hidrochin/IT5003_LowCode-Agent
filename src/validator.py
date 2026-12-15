"""Deterministic, zero-token rule checks on an extracted invoice.

Each violation message is fed back to the model in the revision prompt, so it states the actual
numbers involved. A rule whose inputs are absent is skipped, not failed.
"""

import re
from datetime import date

from src.schema import MANDATORY_FIELDS, InvoiceData, RuleViolation

ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

GRAND_TOTAL_FIELDS = ["subtotal", "discount_amount", "service_charge", "tax_amount", "total_amount"]


def _fmt(x: float) -> str:
    """Render a number without float noise: 1250000.0 -> '1250000', 12.5 -> '12.5'."""
    return f"{x:.15g}"


def _close(computed: float, extracted: float, abs_tol: float, rel_tol: float) -> bool:
    """True if `extracted` is within tolerance of the `computed` (expected) value."""
    return abs(computed - extracted) <= max(abs_tol, rel_tol * abs(computed))


def _is_missing(value: object) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


# ---------------------------------------------------------------- rules


def _check_mandatory(inv: InvoiceData) -> list[RuleViolation]:
    """Rule 1: mandatory fields present; total_amount, if present, is positive."""
    out = []
    for name in MANDATORY_FIELDS:
        if _is_missing(getattr(inv, name)):
            out.append(
                RuleViolation(rule="mandatory", fields=[name], message=f"{name} is missing.")
            )
    if inv.total_amount is not None and inv.total_amount <= 0:
        out.append(
            RuleViolation(
                rule="mandatory",
                fields=["total_amount"],
                message=f"total_amount must be greater than 0, but is {_fmt(inv.total_amount)}.",
            )
        )
    return out


def _check_date(inv: InvoiceData) -> list[RuleViolation]:
    """Rule 2: invoice_date, if present, is a real calendar date in ISO YYYY-MM-DD."""
    value = inv.invoice_date
    if value is None:
        return []
    if ISO_DATE.match(value):
        try:
            date.fromisoformat(value)
            return []
        except ValueError:
            reason = "is not a real calendar date"
    else:
        reason = "is not in ISO format YYYY-MM-DD"
    return [
        RuleViolation(
            rule="date_format",
            fields=["invoice_date"],
            message=f"invoice_date '{value}' {reason}.",
        )
    ]


def _check_line_items(inv: InvoiceData, abs_tol: float, rel_tol: float) -> list[RuleViolation]:
    """Rule 3: quantity x unit_price == amount for every fully populated line item."""
    out = []
    for i, item in enumerate(inv.line_items):
        if item.quantity is None or item.unit_price is None or item.amount is None:
            continue
        computed = item.quantity * item.unit_price
        if not _close(computed, item.amount, abs_tol, rel_tol):
            out.append(
                RuleViolation(
                    rule="line_item_math",
                    fields=[
                        f"line_items[{i}].quantity",
                        f"line_items[{i}].unit_price",
                        f"line_items[{i}].amount",
                    ],
                    message=(
                        f"Line item {i + 1} ({item.description!r}): quantity {_fmt(item.quantity)}"
                        f" × unit_price {_fmt(item.unit_price)} = {_fmt(computed)},"
                        f" but amount is {_fmt(item.amount)}."
                    ),
                )
            )
    return out


def _check_subtotal(inv: InvoiceData, abs_tol: float, rel_tol: float) -> list[RuleViolation]:
    """Rule 4: line item amounts sum to the subtotal."""
    items = inv.line_items
    if not items or inv.subtotal is None or any(it.amount is None for it in items):
        return []
    computed = sum(it.amount for it in items)
    if _close(computed, inv.subtotal, abs_tol, rel_tol):
        return []
    return [
        RuleViolation(
            rule="subtotal_sum",
            fields=["subtotal", "line_items"],
            message=(
                f"Sum of the {len(items)} line item amounts is {_fmt(computed)},"
                f" but subtotal is {_fmt(inv.subtotal)}."
            ),
        )
    ]


def _check_grand_total(inv: InvoiceData, abs_tol: float, rel_tol: float) -> list[RuleViolation]:
    """Rule 5: subtotal - discount + service_charge + tax == total_amount.

    Also accepted without the tax term (tax-inclusive pricing: VAT printed for information only).
    A negative discount (printed as "-5,000") is treated as a positive reduction.
    """
    if inv.subtotal is None or inv.total_amount is None:
        return []
    discount = abs(inv.discount_amount)
    tax = inv.tax_amount or 0.0
    pre_tax = inv.subtotal - discount + inv.service_charge
    with_tax = pre_tax + tax
    total = inv.total_amount
    if _close(with_tax, total, abs_tol, rel_tol) or _close(pre_tax, total, abs_tol, rel_tol):
        return []
    message = (
        f"subtotal {_fmt(inv.subtotal)} - discount_amount {_fmt(discount)}"
        f" + service_charge {_fmt(inv.service_charge)} + tax_amount {_fmt(tax)}"
        f" = {_fmt(with_tax)}, but total_amount is {_fmt(total)}"
    )
    if tax:
        message += f" (tax-inclusive total without tax_amount would be {_fmt(pre_tax)})"
    return [RuleViolation(rule="grand_total", fields=list(GRAND_TOTAL_FIELDS), message=message + ".")]


# ---------------------------------------------------------------- public API


def validate(inv: InvoiceData, abs_tol: float = 1.0, rel_tol: float = 0.001) -> list[RuleViolation]:
    """Run all five rules and return every violation found (empty list = consistent record).

    Tolerance for each comparison is max(abs_tol, rel_tol * |expected|).
    """
    return [
        *_check_mandatory(inv),
        *_check_date(inv),
        *_check_line_items(inv, abs_tol, rel_tol),
        *_check_subtotal(inv, abs_tol, rel_tol),
        *_check_grand_total(inv, abs_tol, rel_tol),
    ]


def is_valid(violations: list[RuleViolation]) -> bool:
    """True iff there are no violations. Consistent does not mean correct."""
    return not violations


def confidence_score(violations: list[RuleViolation]) -> float:
    """Validation signal, not a calibrated probability.

    1 - 0.25 per violation, a further -0.25 if a mandatory field is missing/invalid; in [0, 1].
    """
    score = max(0.0, 1.0 - 0.25 * len(violations))
    if any(v.rule == "mandatory" for v in violations):
        score -= 0.25
    return round(min(1.0, max(0.0, score)), 2)
