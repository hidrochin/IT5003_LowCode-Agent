"""Per-field normalization for scoring predictions against ground truth.

A prediction is correct when it normalizes to the same value as the label: money compares
numerically (`"1.250.000 VND"` == `1250000`), dates as ISO strings, text NFC-normalized,
whitespace-collapsed and case-insensitive with diacritics kept, quantities numerically.

Every normalizer returns `None` for missing or unparseable input, so "absent" and "garbage"
are treated alike: neither matches a labeled value.
"""

import math
import re
import unicodedata
from datetime import date, datetime

# Field families. Line-item fields use their bare names (`amount`, not `line_items[0].amount`).
MONEY_FIELDS: frozenset[str] = frozenset(
    {
        "subtotal",
        "discount_amount",
        "service_charge",
        "tax_amount",
        "total_amount",
        "unit_price",
        "amount",
    }
)
DATE_FIELDS: frozenset[str] = frozenset({"invoice_date"})
TEXT_FIELDS: frozenset[str] = frozenset({"vendor_name", "invoice_number", "description"})
QUANTITY_FIELDS: frozenset[str] = frozenset({"quantity"})

# Optional charges where "not printed" (None) and 0 mean the same thing.
ZERO_DEFAULT_FIELDS: frozenset[str] = frozenset({"discount_amount", "service_charge"})

MONEY_TOLERANCE = 0.005  # absolute; VND has no decimals, IDR receipts rarely do

# ---------------------------------------------------------------- money

# Longest tokens first so "vnđ" is removed whole rather than leaving "vn".
_CURRENCY_RE = re.compile(r"vnđ|vnd|đồng|idr|usd|rp\.?|đ|₫|\$", re.IGNORECASE)
_MONEY_BODY_RE = re.compile(r"[\d.,]+")


def normalize_money(v: object) -> float | None:
    """Parse a money value into a float.

    Accepts numbers and strings such as `"1.250.000 VND"`, `"1,250,000"`, `"Rp 25.000"`,
    `"25.000,-"`, `"-5,000"`, `"(5,000)"`, `"12.50"`, `"1.250.000,50"`.

    Separator heuristic: a separator followed by exactly 3 digits is a thousands separator;
    a final separator followed by 1-2 digits is a decimal point. When both `.` and `,` occur,
    the last one is the decimal point if it occurs once. Anything else is unparseable -> None.
    """
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        f = float(v)
        return f if math.isfinite(f) else None
    if not isinstance(v, str):
        return None

    s = unicodedata.normalize("NFC", v).strip()
    s = _CURRENCY_RE.sub("", s)
    s = re.sub(r"\s+", "", s).replace("−", "-")  # unicode minus
    s = re.sub(r"[.,]-$", "", s)  # Indonesian "25.000,-" = no cents

    negative = False
    if s.startswith("(") and s.endswith(")"):
        negative, s = True, s[1:-1]
    if s and s[0] in "+-":
        negative, s = negative or s[0] == "-", s[1:]
    s = s.rstrip(".,")
    if s and s[0] in ".,":
        s = "0" + s  # ".50" -> "0.50"

    if not s or not _MONEY_BODY_RE.fullmatch(s) or not any(c.isdigit() for c in s):
        return None
    number = _parse_separated_number(s)
    if number is None:
        return None
    return -number if negative else number


def _parse_separated_number(s: str) -> float | None:
    """Parse digits with `.`/`,` separators using the thousands/decimal heuristic."""
    groups = re.split(r"[.,]", s)
    if any(g == "" for g in groups):
        return None  # doubled separator, e.g. "1..000"
    if len(groups) == 1:
        return float(s)

    seps = re.findall(r"[.,]", s)
    last_sep = seps[-1]
    integer_groups, decimal = groups, ""

    if "." in seps and "," in seps:
        # Mixed: the last separator is the decimal point, the other one groups thousands.
        if seps.count(last_sep) != 1:
            return None
        integer_groups, decimal = groups[:-1], groups[-1]
    elif len(groups[-1]) in (1, 2) or (len(groups) == 2 and groups[0] == "0"):
        # "12.50", "1.250.00", or "0.500" (a leading-zero group cannot be thousands).
        integer_groups, decimal = groups[:-1], groups[-1]

    if len(integer_groups) > 1 and (
        len(integer_groups[0]) > 3 or any(len(g) != 3 for g in integer_groups[1:])
    ):
        return None  # e.g. "1.2500", "12345.678", "1.25.000"

    text = "".join(integer_groups) + ("." + decimal if decimal else "")
    return float(text)


# ---------------------------------------------------------------- dates

_VN_DATE_RE = re.compile(r"ng[àa]y\s*(\d{1,2})\s*th[áa]ng\s*(\d{1,2})\s*n[ăa]m\s*(\d{4})")
_YEAR_FIRST_RE = re.compile(r"(?<!\d)(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?!\d)")
_DAY_FIRST_RE = re.compile(r"(?<!\d)(\d{1,2})[-/.](\d{1,2})[-/.](\d{4}|\d{2})(?!\d)")


def normalize_date(v: object) -> str | None:
    """Return the date as ISO `YYYY-MM-DD`, or None if absent or invalid.

    Accepts ISO (`2026-12-15`, optionally with a time part), day-first `DD/MM/YYYY`,
    `DD-MM-YYYY`, `DD.MM.YYYY`, `D/M/YY` (years 00-99 map to 2000-2099), and Vietnamese
    `Ngày 15 tháng 12 năm 2026`. Numeric dates are always read day-first (VN and ID
    convention), never month-first.
    """
    if v is None:
        return None
    if isinstance(v, datetime):
        return v.date().isoformat()
    if isinstance(v, date):
        return v.isoformat()
    if not isinstance(v, str):
        return None

    s = unicodedata.normalize("NFC", v).strip().casefold()
    if m := _VN_DATE_RE.search(s):
        d, mo, y = m.groups()
    elif m := _YEAR_FIRST_RE.search(s):
        y, mo, d = m.groups()
    elif m := _DAY_FIRST_RE.search(s):
        d, mo, y = m.groups()
        if len(y) == 2:
            y = "20" + y
    else:
        return None
    try:
        return date(int(y), int(mo), int(d)).isoformat()
    except ValueError:
        return None


# ---------------------------------------------------------------- text and quantity


def normalize_text(v: object) -> str | None:
    """NFC-normalize, trim, collapse whitespace and casefold. Diacritics are kept.

    NFC comes first because Vietnamese text often arrives decomposed (base letter plus
    combining marks); composed and decomposed forms must compare equal. Numbers are accepted
    for codes such as invoice numbers (`12345` and `12345.0` -> `"12345"`).
    """
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    if isinstance(v, (int, float)):
        v = str(v)
    if not isinstance(v, str):
        return None
    s = " ".join(unicodedata.normalize("NFC", v).split()).casefold()
    return s or None


# Optional "x" prefix, a number (decimal point or comma), then an optional unit/suffix.
_QUANTITY_RE = re.compile(r"[x×]?\s*([+-]?\d+(?:[.,]\d+)?)\s*[^\d.,]*")


def normalize_quantity(v: object) -> float | None:
    """Parse a quantity: `2`, `"2"`, `"2x"`, `"x2"`, `"2 cái"`, `"1,5"` (decimal comma)."""
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        f = float(v)
        return f if math.isfinite(f) else None
    if not isinstance(v, str):
        return None
    s = unicodedata.normalize("NFC", v).strip().casefold()
    m = _QUANTITY_RE.fullmatch(s)
    return float(m.group(1).replace(",", ".")) if m else None


# ---------------------------------------------------------------- matching


def field_kind(field: str) -> str:
    """Return `"money"`, `"date"`, `"text"` or `"quantity"` for a field name.

    Accepts bare names and line-item paths (`line_items[3].amount`, `line_items.amount`).
    """
    name = field.rsplit(".", 1)[-1]
    if name in MONEY_FIELDS:
        return "money"
    if name in DATE_FIELDS:
        return "date"
    if name in TEXT_FIELDS:
        return "text"
    if name in QUANTITY_FIELDS:
        return "quantity"
    raise ValueError(f"unknown field: {field!r}")


def field_match(field: str, pred: object, gt: object) -> bool:
    """True if `pred` matches `gt` after normalization for `field`'s type.

    Presence semantics: a label that normalizes to None (field absent on the document)
    matches only a prediction that is also absent. For `discount_amount` / `service_charge`,
    None and 0 are equal. Money compares with an absolute tolerance of `MONEY_TOLERANCE`.
    """
    kind = field_kind(field)
    if kind == "money":
        p, g = normalize_money(pred), normalize_money(gt)
        if field.rsplit(".", 1)[-1] in ZERO_DEFAULT_FIELDS:
            p, g = p or 0.0, g or 0.0
        if p is None or g is None:
            return p is None and g is None
        return abs(p - g) <= MONEY_TOLERANCE
    if kind == "quantity":
        p, g = normalize_quantity(pred), normalize_quantity(gt)
        if p is None or g is None:
            return p is None and g is None
        return math.isclose(p, g, rel_tol=0, abs_tol=1e-9)
    normalizer = normalize_date if kind == "date" else normalize_text
    return normalizer(pred) == normalizer(gt)
