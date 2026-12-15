"""Tests for the deterministic validator (src/validator.py)."""

import pytest

from src.schema import InvoiceData, LineItem, RuleViolation
from src.validator import confidence_score, is_valid, validate


def make_invoice(**overrides) -> InvoiceData:
    """A clean, rule-consistent VND invoice; override fields to break specific rules."""
    base = dict(
        vendor_name="Cửa hàng Tiện lợi Minh Châu",
        invoice_number="0001234",
        invoice_date="2026-12-15",
        line_items=[
            LineItem(description="Cà phê sữa đá", quantity=2, unit_price=35000, amount=70000),
            LineItem(description="Bánh mì thịt", quantity=1, unit_price=30000, amount=30000),
            LineItem(description="Laptop", quantity=1, unit_price=1150000, amount=1150000),
        ],
        subtotal=1250000,
        tax_amount=125000,
        total_amount=1375000,
    )
    base.update(overrides)
    return InvoiceData(**base)


def rules(violations: list[RuleViolation]) -> list[str]:
    return [v.rule for v in violations]


# ---------------------------------------------------------------- clean record


def test_clean_vnd_invoice_passes():
    violations = validate(make_invoice())
    assert violations == []
    assert is_valid(violations)
    assert confidence_score(violations) == 1.0


# ---------------------------------------------------------------- rule 1: mandatory


def test_missing_total_is_mandatory_violation_with_penalty():
    violations = validate(make_invoice(total_amount=None))
    assert rules(violations) == ["mandatory"]  # grand_total skipped: its input is absent
    assert violations[0].fields == ["total_amount"]
    assert not is_valid(violations)
    assert confidence_score(violations) == 0.5  # 1 - 0.25 - 0.25 mandatory penalty


@pytest.mark.parametrize("total", [0, -1000])
def test_non_positive_total_fails_mandatory(total):
    violations = validate(make_invoice(line_items=[], subtotal=None, total_amount=total))
    assert rules(violations) == ["mandatory"]
    assert violations[0].fields == ["total_amount"]
    assert str(total) in violations[0].message


# ---------------------------------------------------------------- rule 2: date_format


@pytest.mark.parametrize("bad", ["2026-02-30", "15/12/2026", "2026-12-5", "", "15 Dec 2026"])
def test_invalid_dates_fail(bad):
    violations = validate(make_invoice(invoice_date=bad))
    assert rules(violations) == ["date_format"]
    assert violations[0].fields == ["invoice_date"]
    assert bad in violations[0].message


def test_real_calendar_check_message():
    (v,) = validate(make_invoice(invoice_date="2026-02-30"))
    assert "calendar" in v.message


def test_leap_day_passes():
    assert validate(make_invoice(invoice_date="2024-02-29")) == []


def test_date_none_is_skipped():
    assert validate(make_invoice(invoice_date=None)) == []


# ---------------------------------------------------------------- rule 3: line_item_math


def test_line_item_math_failure_names_item_and_numbers():
    items = [
        LineItem(description="A", quantity=1, unit_price=10000, amount=10000),
        LineItem(description="B", quantity=1, unit_price=20000, amount=20000),
        LineItem(description="C", quantity=2, unit_price=15000, amount=35000),
    ]
    violations = validate(make_invoice(line_items=items, subtotal=65000, tax_amount=0,
                                       total_amount=65000))
    assert rules(violations) == ["line_item_math"]
    v = violations[0]
    assert v.fields == [
        "line_items[2].quantity",
        "line_items[2].unit_price",
        "line_items[2].amount",
    ]
    assert "Line item 3" in v.message
    for number in ("2", "15000", "30000", "35000"):
        assert number in v.message


def test_item_missing_quantity_is_skipped():
    items = [LineItem(description="Phở bò", quantity=None, unit_price=50000, amount=999)]
    violations = validate(make_invoice(line_items=items, subtotal=999, tax_amount=None,
                                       total_amount=999))
    assert violations == []


def test_multiple_bad_items_each_reported():
    items = [
        LineItem(description="A", quantity=2, unit_price=1000, amount=3000),
        LineItem(description="B", quantity=3, unit_price=1000, amount=1000),
    ]
    violations = validate(make_invoice(line_items=items, subtotal=4000, tax_amount=0,
                                       total_amount=4000))
    assert rules(violations) == ["line_item_math", "line_item_math"]
    assert violations[1].fields[0] == "line_items[1].quantity"


# ---------------------------------------------------------------- rule 4: subtotal_sum


def test_subtotal_mismatch_fails():
    violations = validate(make_invoice(subtotal=1300000, total_amount=1425000))
    assert rules(violations) == ["subtotal_sum"]
    assert violations[0].fields == ["subtotal", "line_items"]
    assert "1250000" in violations[0].message and "1300000" in violations[0].message


def test_no_line_items_skips_item_rules():
    violations = validate(make_invoice(line_items=[]))
    assert violations == []


def test_item_with_missing_amount_skips_subtotal_rule():
    items = [
        LineItem(description="A", quantity=1, unit_price=1000, amount=1000),
        LineItem(description="B", quantity=1, unit_price=1000, amount=None),
    ]
    violations = validate(make_invoice(line_items=items, subtotal=5000, tax_amount=0,
                                       total_amount=5000))
    assert violations == []


def test_subtotal_none_skips_subtotal_and_grand_total():
    violations = validate(make_invoice(subtotal=None, total_amount=1))
    assert violations == []


# ---------------------------------------------------------------- rule 5: grand_total


def test_grand_total_mismatch_fails_with_computed_value():
    violations = validate(make_invoice(total_amount=1500000))
    assert rules(violations) == ["grand_total"]
    v = violations[0]
    assert v.fields == ["subtotal", "discount_amount", "service_charge", "tax_amount",
                        "total_amount"]
    assert "1375000" in v.message and "1500000" in v.message


def test_tax_inclusive_total_passes():
    # VAT printed for information only: total equals subtotal.
    assert validate(make_invoice(total_amount=1250000)) == []


def test_tax_none_counts_as_zero():
    assert validate(make_invoice(tax_amount=None, total_amount=1250000)) == []


def test_discount_and_service_charge_pass():
    inv = make_invoice(discount_amount=50000, service_charge=62500, tax_amount=126250,
                       total_amount=1388750)
    assert validate(inv) == []


def test_negative_discount_treated_as_reduction():
    inv = make_invoice(discount_amount=-50000, tax_amount=0, total_amount=1200000)
    assert validate(inv) == []


# ---------------------------------------------------------------- tolerance


def test_off_by_one_vnd_passes():
    items = [LineItem(description="A", quantity=3, unit_price=33333, amount=100000)]
    inv = make_invoice(line_items=items, subtotal=100001, tax_amount=10000, total_amount=110000)
    assert validate(inv) == []


def test_off_by_two_on_small_values_fails():
    inv = make_invoice(line_items=[], subtotal=1000, tax_amount=0, total_amount=1002)
    assert rules(validate(inv)) == ["grand_total"]


def test_relative_tolerance_on_large_totals():
    # 0.1% of 1e9 = 1,000,000: a 500,000 rounding gap passes, a 2,000,000 gap does not.
    ok = make_invoice(line_items=[], subtotal=1_000_000_000, tax_amount=0,
                      total_amount=1_000_500_000)
    bad = make_invoice(line_items=[], subtotal=1_000_000_000, tax_amount=0,
                       total_amount=1_002_000_000)
    assert validate(ok) == []
    assert rules(validate(bad)) == ["grand_total"]


def test_custom_tolerance_parameters():
    inv = make_invoice(line_items=[], subtotal=1000, tax_amount=0, total_amount=1050)
    assert rules(validate(inv)) == ["grand_total"]
    assert validate(inv, abs_tol=100) == []


# ---------------------------------------------------------------- confidence_score


def _v(rule: str = "grand_total") -> RuleViolation:
    return RuleViolation(rule=rule, fields=[], message="x")


@pytest.mark.parametrize("n, expected", [(0, 1.0), (1, 0.75), (2, 0.5), (5, 0.0)])
def test_confidence_score_by_violation_count(n, expected):
    assert confidence_score([_v() for _ in range(n)]) == expected


def test_confidence_score_mandatory_penalty_clamped_at_zero():
    assert confidence_score([_v("mandatory")]) == 0.5
    assert confidence_score([_v("mandatory")] + [_v() for _ in range(4)]) == 0.0


def test_is_valid():
    assert is_valid([])
    assert not is_valid([_v()])
