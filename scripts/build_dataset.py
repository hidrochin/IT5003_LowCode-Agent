"""Build the CORD-v2 part of the frozen evaluation set and check the whole set's integrity.

Usage:
    uv run --group data python scripts/build_dataset.py build-cord
    uv run python scripts/build_dataset.py check

build-cord
    Downloads ONLY the test split parquet of `naver-clova-ix/cord-v2` (100 Indonesian receipts,
    CC BY 4.0) into data/raw/ (gitignored), maps each receipt's `gt_parse` labels into
    `InvoiceData`, drops receipts whose labels can't be mapped cleanly or contradict our
    validation rules, picks 15 easy + 15 hard receipts deterministically, writes
    data/images/cord_NNN.jpg, replaces the cord records in data/ground_truth.json (the tracked,
    CORD-only file; vn records live in data/local/ground_truth_vn.json and are never touched),
    and writes data/cord_provenance.json (id -> original split/index, the dataset revision, and
    every exclusion with its reason).

check
    Integrity checker over the combined ground truth (data/ground_truth.json + the local
    data/local/ground_truth_vn.json if present, via eval.dataset.load_ground_truth). Exits
    non-zero on real errors, including vn data outside data/local/ (the repo is public).

Label mapping (CORD `gt_parse` -> InvoiceData), from the actual JSON, not the README:
    menu.nm          -> line_items[].description
    menu.cnt         -> quantity      ("2", "1X", "1 x", "x2", "1.00")
    menu.unitprice   -> unit_price    ("@20,000", "@ 12.000"; None when not printed)
    menu.price       -> amount        (verified: it is the LINE TOTAL, e.g. cnt 6 / price 54,000;
                                       falls back to menu.itemsubtotal if price is absent)
    sub_total.subtotal_price                       -> subtotal
    sub_total.discount_price                       -> discount_amount (stored positive)
    sub_total.service_price + othersvc_price       -> service_charge
    sub_total.tax_price                            -> tax_amount ("-" = not stated -> unlabeled)
    total.total_price                              -> total_amount
    vendor_name / invoice_number / invoice_date    -> None, never labeled (removed from CORD)
    Ignored: menu.num (product code), menu.etc (category), sub_total.etc (breakdowns / rounding),
             total.{cashprice, changeprice, creditcardprice, emoneyprice, menuqty_cnt,
             menutype_cnt, total_etc}; sub-items (`menu.sub`) whose price is absent or 0
             (modifiers such as sugar level or "Less Ice").
    A field given as a list of values (e.g. subtotal_price ["46.636", "46.636"]) is accepted
    only if all values parse to the same number.

Selection (deterministic):
    1. Exclude receipts that can't be mapped cleanly or are internally inconsistent; each
       exclusion has one reason (the first that applies, checks in the order of EXCLUSION_REASONS).
    2. Tier: easy = <=4 items and no discount/service/tax (> 0);
             hard = >=6 items OR any discount/service/tax (> 0).
       5-item receipts without charges fit neither tier and are not used.
    3. Take the first 15 of each tier by original test-split index. If a tier has fewer than
       15, take all of it and fill from the other tier (reported). Numbering: easy receipts
       first, then hard, each in original-index order.

Consistency uses the project validator's tolerance (|a - b| <= max(1, 0.001 * |expected|)) so the
ground truth never trips a rule and sends the correction loop after phantom errors. In addition,
when a receipt prints no subtotal, the item amounts must still reconcile with the total.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.dataset import cord_gt_path, load_ground_truth, vn_gt_path, vn_images_dir  # noqa: E402
from src.schema import (  # noqa: E402
    SCALAR_FIELDS,
    GroundTruth,
    GroundTruthRecord,
    InvoiceData,
    LineItem,
)

DATA = ROOT / "data"
IMAGES = DATA / "images"
GT_PATH = cord_gt_path(DATA)
PROVENANCE_PATH = DATA / "cord_provenance.json"
RAW_DIR = DATA / "raw" / "cord-v2"

HF_REPO = "naver-clova-ix/cord-v2"
HF_SPLIT = "test"
HF_PATTERN = f"data/{HF_SPLIT}-*.parquet"

N_PER_TIER = 15
MAX_SIDE = 1600
JPEG_QUALITY = 90
ABS_TOL = 1.0
REL_TOL = 0.001
EXPECTED_VN = 18  # frozen 23 Dec 2026 (planned 25; user accepted 18)
EXPECTED_CORD = 30

VALID_LABELED_FIELDS = (*SCALAR_FIELDS, "line_items")
CORD_UNLABELED = ("vendor_name", "invoice_number", "invoice_date")

EXCLUSION_REASONS = {
    "void_menu": "receipt has voided menu items",
    "unknown_label_group": "top-level label group we don't map",
    "unparseable_value": "a money/quantity string we can't parse",
    "ambiguous_value": "a field given as several different values",
    "missing_total": "no total.total_price",
    "item_missing_price": "a menu item has no price (size/modifier rows, unpriced items)",
    "item_level_discount": "per-item discount (no place for it in the schema)",
    "priced_sub_item": "sub-item with a non-zero price (would break the item sum)",
    "line_item_math": "quantity x unit_price != amount",
    "items_vs_subtotal": "sum of item amounts != subtotal",
    "subtotal_vs_total": "subtotal - discount + service (+ tax) != total",
    "items_vs_total": "no subtotal printed and item amounts don't reconcile with total",
}


class Reject(Exception):
    """A receipt that can't be used; `reason` is a key of EXCLUSION_REASONS."""

    def __init__(self, reason: str, detail: str):
        assert reason in EXCLUSION_REASONS, reason
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


# ---------------------------------------------------------------- parsing

_MONEY_JUNK = re.compile(r"(?i)rp\.?|idr|[@*\[\]\s]")


def parse_money(raw: str) -> float | None:
    """Parse a CORD money string. Returns None for an explicit "not stated" ("-", "")
    and raises ValueError for anything unparseable.

    "25,000" / "25.000" / "Rp. 111,000" / "@ 12.000" / "*46000" / "[145,900]" -> 25000 ...
    "9.500,00" -> 9500;  "45,000.00" -> 45000;  "48982.68" -> 48982.68
    "-5,000" -> -5000;  "(0)" -> 0;  "-2 600" -> -2600
    A separator followed by exactly 2 trailing digits is a decimal point; any other
    separator is a thousands separator (IDR has no minor unit in practice).
    """
    s = raw.strip()
    neg = False
    if s.startswith("(") and s.endswith(")"):
        neg, s = True, s[1:-1]
    s = _MONEY_JUNK.sub("", s)
    if s.startswith("-"):
        neg, s = True, s[1:]
    if s in ("", "-"):
        return None
    if not re.fullmatch(r"\d[\d.,]*", s):
        raise ValueError(f"unparseable money {raw!r}")
    decimals = ""
    m = re.search(r"[.,](\d{2})$", s)
    if m:
        decimals, s = m.group(1), s[: m.start()]
    digits = re.sub(r"[.,]", "", s)
    value = float(f"{digits}.{decimals or '0'}")
    return -value if neg and value else value


def parse_qty(raw: str) -> float:
    """'2', '1X', '1 x', 'x2', '2x', '1.00' -> float."""
    s = re.sub(r"[xX\s]", "", raw)
    if not re.fullmatch(r"\d+(\.\d+)?", s):
        raise ValueError(f"unparseable quantity {raw!r}")
    return float(s)


def _single(raw: object, field: str) -> str:
    """Collapse a field that may be a list of strings; reject differing duplicates."""
    if isinstance(raw, list):
        vals = {parse_money(v) for v in raw}
        if len(vals) != 1:
            raise Reject("ambiguous_value", f"{field}={raw}")
        return raw[0]
    if not isinstance(raw, str):
        raise Reject("unparseable_value", f"{field}={raw!r}")
    return raw


def _money(group: dict, key: str, field: str) -> float | None:
    if key not in group:
        return None
    raw = _single(group[key], field)
    try:
        return parse_money(raw)
    except ValueError:
        raise Reject("unparseable_value", f"{field}={raw!r}") from None


def _as_list(x: object) -> list[dict]:
    if x is None:
        return []
    return x if isinstance(x, list) else [x]


def _close(expected: float, actual: float) -> bool:
    return abs(expected - actual) <= max(ABS_TOL, REL_TOL * abs(expected))


# ---------------------------------------------------------------- mapping


def map_receipt(gt_parse: dict) -> tuple[InvoiceData, list[str]]:
    """Map one CORD `gt_parse` to (InvoiceData, labeled_fields). Raises Reject."""
    if "void_menu" in gt_parse:
        raise Reject("void_menu", "void_menu present")
    unknown = set(gt_parse) - {"menu", "sub_total", "total"}
    if unknown:
        raise Reject("unknown_label_group", ",".join(sorted(unknown)))

    items: list[LineItem] = []
    for i, m in enumerate(_as_list(gt_parse.get("menu"))):
        f = f"menu[{i}]"
        if "discountprice" in m:
            raise Reject("item_level_discount", f"{f}.discountprice={m['discountprice']!r}")
        price = _money(m, "price", f"{f}.price")
        itemsub = _money(m, "itemsubtotal", f"{f}.itemsubtotal")
        if price is not None and itemsub is not None and not _close(price, itemsub):
            raise Reject("item_level_discount", f"{f} price {price} != itemsubtotal {itemsub}")
        amount = price if price is not None else itemsub
        if amount is None:
            raise Reject("item_missing_price", f"{f} {m.get('nm')!r}")
        for j, sub in enumerate(_as_list(m.get("sub"))):
            sp = _money(sub, "price", f"{f}.sub[{j}].price")
            if sp:
                raise Reject("priced_sub_item", f"{f}.sub[{j}] {sub.get('nm')!r} price {sp}")
        qty = None
        if "cnt" in m:
            try:
                qty = parse_qty(_single(m["cnt"], f"{f}.cnt"))
            except ValueError:
                raise Reject("unparseable_value", f"{f}.cnt={m['cnt']!r}") from None
        unit = _money(m, "unitprice", f"{f}.unitprice")
        desc = _single(m.get("nm", ""), f"{f}.nm").strip()
        items.append(LineItem(description=desc, quantity=qty, unit_price=unit, amount=amount))

    st = gt_parse.get("sub_total") or {}
    tot = gt_parse.get("total") or {}
    subtotal = _money(st, "subtotal_price", "subtotal_price")
    discount = _money(st, "discount_price", "discount_price")
    service = _money(st, "service_price", "service_price")
    othersvc = _money(st, "othersvc_price", "othersvc_price")
    tax = _money(st, "tax_price", "tax_price")
    total = _money(tot, "total_price", "total_price")
    if total is None:
        raise Reject("missing_total", f"total keys: {sorted(tot)}")

    inv = InvoiceData(
        line_items=items,
        subtotal=subtotal,
        discount_amount=abs(discount or 0.0),
        service_charge=(service or 0.0) + (othersvc or 0.0),
        tax_amount=tax,
        total_amount=total,
    )
    _check_consistency(inv)

    present = {"subtotal": subtotal, "tax_amount": tax, "total_amount": total}
    labeled = [
        name
        for name in SCALAR_FIELDS
        if name in ("discount_amount", "service_charge") or present.get(name) is not None
    ]
    labeled.append("line_items")
    return inv, labeled


def _check_consistency(inv: InvoiceData) -> None:
    """Mirror validator rules 3-5 on the label (plus items-vs-total when no subtotal)."""
    for i, it in enumerate(inv.line_items):
        if it.quantity is not None and it.unit_price is not None and it.amount is not None:
            if not _close(it.quantity * it.unit_price, it.amount):
                raise Reject(
                    "line_item_math",
                    f"item {i}: {it.quantity} x {it.unit_price} != {it.amount}",
                )
    items_sum = sum(it.amount or 0.0 for it in inv.line_items)
    if inv.subtotal is not None and not _close(items_sum, inv.subtotal):
        raise Reject("items_vs_subtotal", f"sum {items_sum} != subtotal {inv.subtotal}")
    base = inv.subtotal if inv.subtotal is not None else items_sum
    pre_tax = base - inv.discount_amount + inv.service_charge
    with_tax = pre_tax + (inv.tax_amount or 0.0)
    assert inv.total_amount is not None
    if not (_close(with_tax, inv.total_amount) or _close(pre_tax, inv.total_amount)):
        reason = "subtotal_vs_total" if inv.subtotal is not None else "items_vs_total"
        raise Reject(
            reason,
            f"{base} - {inv.discount_amount} + {inv.service_charge} + {inv.tax_amount or 0}"
            f" = {with_tax} != total {inv.total_amount}",
        )


def tier_of(inv: InvoiceData) -> str | None:
    charges = inv.discount_amount > 0 or inv.service_charge > 0 or (inv.tax_amount or 0) > 0
    n = len(inv.line_items)
    if n >= 6 or charges:
        return "hard"
    if n <= 4:
        return "easy"
    return None


# ---------------------------------------------------------------- build-cord


def _download() -> tuple[Path, str]:
    """Download only the test parquet; return (path, dataset commit sha)."""
    from huggingface_hub import HfApi, snapshot_download

    sha = HfApi().dataset_info(HF_REPO).sha
    snapshot_download(
        HF_REPO,
        repo_type="dataset",
        revision=sha,
        allow_patterns=[HF_PATTERN],
        local_dir=RAW_DIR,
    )
    files = sorted((RAW_DIR / "data").glob(f"{HF_SPLIT}-*.parquet"))
    if len(files) != 1:
        sys.exit(f"expected exactly one {HF_SPLIT} parquet in {RAW_DIR / 'data'}, got {files}")
    return files[0], sha


def _save_image(png_bytes: bytes, dest: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(io.BytesIO(png_bytes)) as im:
        im = im.convert("RGB")
        im.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)  # keeps aspect, never enlarges
        im.save(dest, "JPEG", quality=JPEG_QUALITY, optimize=True)
        return im.size


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_cord() -> int:
    import pyarrow.parquet as pq

    parquet, revision = _download()
    table = pq.read_table(parquet)
    gts = [json.loads(s) for s in table.column("ground_truth").to_pylist()]
    images = table.column("image").to_pylist()
    print(f"Loaded {len(gts)} receipts from {parquet.relative_to(ROOT)} (revision {revision[:12]})")

    eligible: dict[str, list[tuple[int, InvoiceData, list[str]]]] = {"easy": [], "hard": []}
    excluded: list[dict] = []
    untiered: list[int] = []
    for idx, gt in enumerate(gts):
        try:
            inv, labeled = map_receipt(gt["gt_parse"])
        except Reject as r:
            excluded.append({"index": idx, "reason": r.reason, "detail": r.detail})
            continue
        tier = tier_of(inv)
        if tier is None:
            untiered.append(idx)
        else:
            eligible[tier].append((idx, inv, labeled))

    # Pick 15 + 15 by original index; fill a short tier from the other.
    picks = {t: eligible[t][:N_PER_TIER] for t in eligible}
    notes = []
    for short, other in (("easy", "hard"), ("hard", "easy")):
        missing = N_PER_TIER - len(picks[short])
        if missing > 0:
            extra = eligible[other][len(picks[other]) : len(picks[other]) + missing]
            picks[other] += extra
            notes.append(f"{short} tier has only {len(picks[short])} eligible; "
                         f"filled {len(extra)} from {other}")

    IMAGES.mkdir(parents=True, exist_ok=True)
    for old in IMAGES.glob("cord_*.jpg"):
        old.unlink()

    records: list[GroundTruthRecord] = []
    prov_records = {}
    n = 0
    for tier in ("easy", "hard"):
        for idx, inv, labeled in picks[tier]:
            n += 1
            rid = f"cord_{n:03d}"
            rel = f"images/{rid}.jpg"
            size = _save_image(images[idx]["bytes"], DATA / rel)
            records.append(
                GroundTruthRecord(
                    id=rid, image=rel, subset="cord", tier=tier, labeled_fields=labeled, label=inv
                )
            )
            meta = gts[idx].get("meta", {})
            prov_records[rid] = {
                "split": HF_SPLIT,
                "index": idx,
                "image_id": meta.get("image_id"),
                "original_size": meta.get("image_size"),
                "saved_size": {"width": size[0], "height": size[1]},
                "tier": tier,
            }

    # Merge: keep every other non-local record, replace the cord ones. vn never goes in this
    # tracked file (it lives in data/local/ground_truth_vn.json).
    kept = []
    if GT_PATH.exists():
        old = GroundTruth.model_validate_json(GT_PATH.read_text(encoding="utf-8"))
        kept = [r for r in old.records if r.subset not in ("cord", "vn")]
    gt_out = GroundTruth(records=[*kept, *records])
    GT_PATH.write_text(
        json.dumps(gt_out.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    reason_counts = Counter(e["reason"] for e in excluded)
    provenance = {
        "source": f"https://huggingface.co/datasets/{HF_REPO}",
        "license": "CC BY 4.0",
        "revision": revision,
        "split": HF_SPLIT,
        "parquet": str(parquet.relative_to(RAW_DIR)),
        "parquet_sha256": _sha256(parquet),
        "selection": {
            "rule": "first N per tier by original test-split index; see scripts/build_dataset.py",
            "per_tier": N_PER_TIER,
            "eligible": {t: [i for i, _, _ in eligible[t]] for t in eligible},
            "untiered_5_items_no_charges": untiered,
            "notes": notes,
        },
        "exclusion_counts": dict(sorted(reason_counts.items())),
        "exclusions": excluded,
        "records": prov_records,
    }
    PROVENANCE_PATH.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")

    # Report.
    print(f"\nExcluded {len(excluded)} / {len(gts)}:")
    for reason in EXCLUSION_REASONS:
        if reason_counts[reason]:
            print(f"  {reason:22s} {reason_counts[reason]:3d}  ({EXCLUSION_REASONS[reason]})")
    print(f"Untiered (5 items, no charges): {len(untiered)} {untiered}")
    print(f"Eligible: easy {len(eligible['easy'])}, hard {len(eligible['hard'])}")
    for note in notes:
        print(f"NOTE: {note}")
    print(f"Selected: easy {len(picks['easy'])}, hard {len(picks['hard'])}")
    print(f"Kept {len(kept)} non-cord record(s); wrote {len(gt_out.records)} records to "
          f"{GT_PATH.relative_to(ROOT)}")
    print(f"Wrote {PROVENANCE_PATH.relative_to(ROOT)}")
    return 0


# ---------------------------------------------------------------- check


def check() -> int:
    errors: list[str] = []
    warnings: list[str] = []

    gt_path, vn_path = cord_gt_path(DATA), vn_gt_path(DATA)
    if not gt_path.exists():
        print(f"ERROR: {_show(gt_path)} not found")
        return 1
    try:
        gt = load_ground_truth(DATA)
    except Exception as e:  # pydantic.ValidationError, bad JSON, or vn data in the wrong file
        print(f"ERROR: cannot load the ground truth ({_show(gt_path)} + {_show(vn_path)}):\n{e}")
        return 1

    ids = Counter(r.id for r in gt.records)
    for rid, c in ids.items():
        if c > 1:
            errors.append(f"duplicate id {rid!r} ({c}x)")

    referenced = set()
    for r in gt.records:
        img = DATA / r.image
        referenced.add(img.resolve())
        if not img.is_file():
            errors.append(f"{r.id}: image {r.image} not found")
        if not r.id.startswith(f"{r.subset}_"):
            warnings.append(f"{r.id}: id prefix doesn't match subset {r.subset!r}")
        bad = [f for f in r.labeled_fields if f not in VALID_LABELED_FIELDS]
        if bad:
            errors.append(f"{r.id}: invalid labeled_fields {bad}")
        if len(set(r.labeled_fields)) != len(r.labeled_fields):
            warnings.append(f"{r.id}: duplicate entries in labeled_fields")
        # On vn a labeled null means "not printed, must be null"; elsewhere it is a mapping bug.
        for f in r.labeled_fields:
            if f in SCALAR_FIELDS and getattr(r.label, f) is None and r.subset != "vn":
                errors.append(f"{r.id}: {f} is labeled but its value is null")
        if "line_items" in r.labeled_fields and not r.label.line_items:
            errors.append(f"{r.id}: line_items labeled but empty")
        if r.subset == "cord":
            leaked = [f for f in CORD_UNLABELED if f in r.labeled_fields]
            if leaked:
                errors.append(f"{r.id}: CORD has no labels for {leaked}")
            if r.tier is None:
                warnings.append(f"{r.id}: cord record without tier")
        if r.subset == "vn" and not r.image.startswith("local/"):
            errors.append(f"{r.id}: vn image {r.image} is outside data/local/ (the repo is public)")

    # Ground truth should not trip our own rules (would make the loop chase phantom errors).
    try:
        from src.validator import validate
    except Exception as e:  # validator is developed concurrently; don't block the check on it
        warnings.append(f"skipped rule check on labels (src.validator not importable: {e})")
    else:
        for r in gt.records:
            for v in validate(r.label):
                warnings.append(f"{r.id}: label violates rule {v.rule}: {v.message}")

    for folder in (IMAGES, vn_images_dir(DATA)):
        if not folder.is_dir():
            continue
        for p in sorted(folder.iterdir()):
            if folder == IMAGES and p.name.startswith("vn_"):
                errors.append(f"{p.relative_to(DATA)}: vn image in a tracked folder; it belongs "
                              "in data/local/images/ (the repo is public)")
            elif p.suffix.lower() in (".jpg", ".jpeg", ".png", ".pdf") and p.resolve() not in referenced:
                warnings.append(f"unreferenced image {p.relative_to(DATA)}")

    by_subset = Counter(r.subset for r in gt.records)
    by_tier = Counter((r.subset, r.tier) for r in gt.records)
    if by_subset["vn"] != EXPECTED_VN:
        warnings.append(f"vn subset has {by_subset['vn']} records (expected {EXPECTED_VN})")
    if by_subset["cord"] != EXPECTED_CORD:
        warnings.append(f"cord subset has {by_subset['cord']} records (expected {EXPECTED_CORD})")

    sources = _show(gt_path) + (f" + {_show(vn_path)}" if vn_path.exists() else "")
    print(f"{sources}: {len(gt.records)} records (version {gt.version})")
    for subset in ("vn", "cord"):
        tiers = ", ".join(
            f"{t or 'untiered'} {c}" for (s, t), c in sorted(by_tier.items(), key=str) if s == subset
        )
        print(f"  {subset:4s} {by_subset[subset]:3d}" + (f"  ({tiers})" if tiers else ""))
    for w in warnings:
        print(f"WARNING: {w}")
    for e in errors:
        print(f"ERROR: {e}")
    print("FAIL" if errors else "OK", f"- {len(errors)} error(s), {len(warnings)} warning(s)")
    return 1 if errors else 0


def _show(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build-cord", help="download CORD-v2 test split and build the cord subset")
    sub.add_parser("check", help="integrity check of the CORD + local vn ground truth")
    args = parser.parse_args()
    sys.exit(build_cord() if args.cmd == "build-cord" else check())


if __name__ == "__main__":
    main()
