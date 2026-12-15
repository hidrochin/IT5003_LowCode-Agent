import unicodedata
from datetime import date, datetime

import pytest

from eval.normalize import (
    field_kind,
    field_match,
    normalize_date,
    normalize_money,
    normalize_quantity,
    normalize_text,
)

# ---------------------------------------------------------------- money


@pytest.mark.parametrize(
    "raw, expected",
    [
        (1250000, 1250000.0),
        (1250000.0, 1250000.0),
        ("1250000", 1250000.0),
        ("1.250.000 VND", 1250000.0),
        ("1.250.000 vnđ", 1250000.0),
        ("1.250.000 VNĐ", 1250000.0),
        ("1,250,000", 1250000.0),
        ("1.250.000đ", 1250000.0),
        ("1.250.000 ₫", 1250000.0),
        ("1 250 000 đồng", 1250000.0),
        ("Rp 25.000", 25000.0),
        ("Rp. 25.000", 25000.0),
        ("IDR 25,000", 25000.0),
        ("25.000,-", 25000.0),
        ("25,000", 25000.0),  # CORD style
        ("$12.50", 12.5),
        ("-5,000", -5000.0),
        ("−5.000", -5000.0),  # unicode minus
        ("(5,000)", -5000.0),
        ("-Rp 5.000", -5000.0),
        ("12.50", 12.5),
        ("12,5", 12.5),
        ("1.250.000,50", 1250000.5),
        ("1,250,000.50", 1250000.5),
        ("1,250.500", 1250.5),  # mixed: last separator is decimal
        ("0.500", 0.5),  # leading-zero group cannot be thousands
        (".50", 0.5),
        ("1250000.0", 1250000.0),
        ("  45.000  ", 45000.0),
        ("0", 0.0),
    ],
)
def test_normalize_money_parses(raw, expected):
    assert normalize_money(raw) == pytest.approx(expected)


@pytest.mark.parametrize(
    "raw",
    [None, "", "   ", "VND", "Rp", "abc", "12a", "1..000", "1.2500", "1.25.000", "12345.678",
     "1,250,000.50.1", True, float("nan"), float("inf"), [1]],
)
def test_normalize_money_rejects(raw):
    assert normalize_money(raw) is None


# ---------------------------------------------------------------- dates


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("2026-12-15", "2026-12-15"),
        ("2026-12-15T10:30:00", "2026-12-15"),
        ("2026/12/05", "2026-12-05"),
        ("15/12/2026", "2026-12-15"),
        ("15-12-2026", "2026-12-15"),
        ("15.12.2026", "2026-12-15"),
        ("5/1/26", "2026-01-05"),
        ("05/01/2026", "2026-01-05"),  # day-first, not 1 May
        ("03/04/2026", "2026-04-03"),  # ambiguous: still day-first
        ("15/12/2026 10:30", "2026-12-15"),
        ("Ngày 15 tháng 12 năm 2026", "2026-12-15"),
        ("ngày 5 tháng 1 năm 2027", "2027-01-05"),
        ("Ngày 15 tháng 12 năm 2026", "2026-12-15"),
        (unicodedata.normalize("NFD", "Ngày 15 tháng 12 năm 2026"), "2026-12-15"),
        (date(2026, 12, 15), "2026-12-15"),
        (datetime(2026, 12, 15, 9, 0), "2026-12-15"),
    ],
)
def test_normalize_date_parses(raw, expected):
    assert normalize_date(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [None, "", "not a date", "12/25/2026", "31/02/2026", "2026-13-01", "32/01/2026", 20261215],
)
def test_normalize_date_rejects(raw):
    # 12/25/2026 is month-first; read day-first it has month 25, so it is invalid.
    assert normalize_date(raw) is None


# ---------------------------------------------------------------- text


def test_normalize_text_nfc_equals_nfd():
    composed = unicodedata.normalize("NFC", "Công ty TNHH Phú Mỹ")
    decomposed = unicodedata.normalize("NFD", "Công ty TNHH Phú Mỹ")
    assert composed != decomposed  # sanity: different code points
    assert normalize_text(composed) == normalize_text(decomposed)


def test_normalize_text_keeps_diacritics():
    assert normalize_text("Công ty") == "công ty"
    assert normalize_text("Công ty") != normalize_text("Cong ty")
    assert normalize_text("ĐIỆN MÁY XANH") == "điện máy xanh"


def test_normalize_text_whitespace_and_case():
    assert normalize_text("  Công   ty\tTNHH \n ABC ") == "công ty tnhh abc"


@pytest.mark.parametrize("raw", [None, "", "   ", True])
def test_normalize_text_empty(raw):
    assert normalize_text(raw) is None


def test_normalize_text_numbers():
    assert normalize_text(12345) == "12345"
    assert normalize_text(12345.0) == "12345"


# ---------------------------------------------------------------- quantity


@pytest.mark.parametrize(
    "raw, expected",
    [(2, 2.0), (2.0, 2.0), ("2", 2.0), ("2x", 2.0), ("2 x", 2.0), ("x2", 2.0), ("X 2", 2.0),
     ("×3", 3.0), ("2 cái", 2.0), ("1.5", 1.5), ("1,5", 1.5), ("0.25kg", 0.25)],
)
def test_normalize_quantity_parses(raw, expected):
    assert normalize_quantity(raw) == expected


@pytest.mark.parametrize("raw", [None, "", "abc", "2 x 15.000", True])
def test_normalize_quantity_rejects(raw):
    assert normalize_quantity(raw) is None


# ---------------------------------------------------------------- field_match


def test_field_kind_dispatch():
    assert field_kind("total_amount") == "money"
    assert field_kind("line_items[3].amount") == "money"
    assert field_kind("line_items.unit_price") == "money"
    assert field_kind("invoice_date") == "date"
    assert field_kind("invoice_number") == "text"
    assert field_kind("line_items[0].description") == "text"
    assert field_kind("line_items[0].quantity") == "quantity"
    with pytest.raises(ValueError):
        field_kind("is_valid")


def test_field_match_money():
    assert field_match("total_amount", "1.250.000 VND", 1250000)
    assert field_match("total_amount", 25000, "25,000")
    assert field_match("total_amount", 100.004, 100)  # within 0.005
    assert not field_match("total_amount", 100.01, 100)
    assert not field_match("total_amount", 1250000, 125000)
    assert not field_match("total_amount", None, 1250000)
    assert not field_match("total_amount", 1250000, None)
    assert field_match("tax_amount", None, None)
    assert field_match("tax_amount", "", None)  # empty counts as absent


def test_field_match_zero_default_fields():
    for f in ("discount_amount", "service_charge"):
        assert field_match(f, 0, None)
        assert field_match(f, None, 0)
        assert field_match(f, None, None)
        assert not field_match(f, 5000, None)
    # tax_amount is not zero-defaulted: 0 is a claim, None is "not printed".
    assert not field_match("tax_amount", 0, None)


def test_field_match_text_and_presence():
    nfd = unicodedata.normalize("NFD", "Công ty TNHH")
    assert field_match("vendor_name", nfd, "  CÔNG TY  tnhh ")
    assert not field_match("vendor_name", "Cong ty TNHH", "Công ty TNHH")
    assert field_match("invoice_number", "0001234", "0001234")
    assert not field_match("invoice_number", "1234", "0001234")
    # Label absent: only an absent prediction matches.
    assert field_match("invoice_number", None, None)
    assert field_match("invoice_number", "  ", None)
    assert not field_match("invoice_number", "HD-001", None)


def test_field_match_date_and_quantity():
    assert field_match("invoice_date", "15/12/2026", "2026-12-15")
    assert not field_match("invoice_date", "12/15/2026", "2026-12-15")
    assert not field_match("invoice_date", "garbage", "2026-12-15")
    assert field_match("invoice_date", None, None)
    assert field_match("line_items[0].quantity", "2", 2.0)
    assert field_match("quantity", "2x", 2)
    assert not field_match("quantity", 2.5, 2)
    assert not field_match("quantity", None, 1)
