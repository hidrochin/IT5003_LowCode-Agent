"""Draw the synthetic invoice set for the operations simulation (scripts/ops_simulate.py).

Twenty fictitious Vietnamese VAT invoices, each marked "HÓA ĐƠN MẪU / SAMPLE", from made-up
companies (names end in "DEMO", tax codes 01000000xx), with their ground truth. The set mixes what
an accounts-payable inbox really gets: clean small invoices, amounts above the approval threshold,
printed arithmetic errors, re-photographed duplicates, a future date, a receipt without an invoice
number, and degraded scans (blur, noise, skew, low resolution) on which the model makes real
mistakes. Everything is seeded, so a rerun draws the same pixels.

Writes dify/samples/ops/syn_XX.jpg and eval/ops_scenarios.json (ground truth + scenario).
Run: uv run python dify/samples/make_ops_samples.py
"""

import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).with_name("ops")
SCENARIOS = ROOT / "eval" / "ops_scenarios.json"
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
WIDTH = 1240
SAVE_WIDTH = 900  # stored size; keeps each file around 50-80 KB
SEED = 2026

BUYER = "CÔNG TY CỔ PHẦN DEMO"
VENDORS = {
    "hoasen": ("CÔNG TY TNHH VĂN PHÒNG PHẨM HOA SEN DEMO", "0100000011"),
    "binhminh": ("CÔNG TY TNHH DỊCH VỤ ẨM THỰC BÌNH MINH DEMO", "0100000022"),
    "anhduong": ("CÔNG TY TNHH VỆ SINH CÔNG NGHIỆP ÁNH DƯƠNG DEMO", "0100000033"),
    "phuongnam": ("CÔNG TY CỔ PHẦN GIẢI PHÁP CNTT PHƯƠNG NAM DEMO", "0100000044"),
    "minhan": ("CÔNG TY TNHH THIẾT BỊ VĂN PHÒNG MINH AN DEMO", "0100000055"),
    "thanhdat": ("CÔNG TY TNHH VẬN TẢI THÀNH ĐẠT DEMO", "0100000066"),
    "haiau": ("CÔNG TY TNHH IN ẤN HẢI ÂU DEMO", "0100000077"),
    "gocpho": ("QUÁN CÀ PHÊ GÓC PHỐ DEMO", None),
}

# Each invoice: vendor, number (None = not printed), ISO date, date style, items
# (description, unit, qty, unit_price[, printed amount]), VAT rate (None = no VAT line),
# discount, an optional printed total that differs from the true one, the reviewer's decision
# if the invoice reaches the review form, why, and the degradation applied to the image.
INVOICES = [
    dict(id="syn_01", vendor="hoasen", number="0000412", date="2026-12-02", style="slash",
         items=[("Giấy in A4 70gsm", "Ram", 10, 65000), ("Bút bi xanh", "Hộp", 5, 45000),
                ("Bìa hồ sơ nhựa", "Cái", 20, 8000)], vat=10,
         kind="clean", note="Clean small invoice, first from this vendor."),
    dict(id="syn_02", vendor="binhminh", number="0001187", date="2026-12-05", style="words",
         items=[("Suất ăn trưa văn phòng", "Suất", 40, 35000),
                ("Nước suối 500ml", "Chai", 40, 5000)], vat=8,
         kind="clean", note="Clean small invoice, date printed in words."),
    dict(id="syn_03", vendor="anhduong", number="0000096", date="2026-12-01", style="slash",
         items=[("Dịch vụ vệ sinh văn phòng tháng 11/2026", "Tháng", 1, 6500000)], vat=8,
         kind="clean", note="Clean single-line service invoice."),
    dict(id="syn_04", vendor="phuongnam", number="0002315", date="2026-12-08", style="slash",
         items=[("Chuột không dây", "Cái", 10, 180000), ("Bàn phím có dây", "Cái", 10, 250000),
                ("Cáp HDMI 2m", "Sợi", 15, 75000),
                ("Dịch vụ cài đặt phần mềm", "Lần", 1, 1500000)], vat=10,
         kind="clean", note="Clean four-line invoice."),
    dict(id="syn_05", vendor="hoasen", number="0000431", date="2026-12-12", style="slash",
         items=[("Sổ tay A5", "Quyển", 30, 25000), ("Kẹp giấy", "Hộp", 10, 12000)], vat=10,
         kind="clean", note="Second invoice from a known vendor."),
    dict(id="syn_06", vendor="minhan", number="0001802", date="2026-12-09", style="slash",
         items=[("Máy photocopy đa năng MC-2050", "Cái", 1, 38500000),
                ("Hợp đồng bảo trì 12 tháng", "Gói", 1, 4800000)], vat=10,
         kind="high_amount", note="Above the approval threshold: manager signs off."),
    dict(id="syn_07", vendor="thanhdat", number="0000758", date="2026-12-10", style="words",
         items=[("Cước vận chuyển Hà Nội - TP.HCM (container 20ft)", "Chuyến", 2, 12500000),
                ("Phí bốc xếp", "Lần", 2, 1200000)], vat=8,
         kind="high_amount", note="Above the approval threshold: manager signs off."),
    dict(id="syn_08", vendor="phuongnam", number="0002342", date="2026-12-15", style="slash",
         items=[("Máy chủ rack 1U SR-310", "Bộ", 2, 52000000),
                ("Ổ cứng SSD 1.92TB", "Cái", 4, 6750000)], vat=10,
         kind="high_amount", note="Large IT purchase: manager signs off."),
    dict(id="syn_09", vendor="binhminh", number="0001203", date="2026-12-18", style="slash",
         items=[("Tiệc tất niên - set menu", "Bàn", 6, 2850000, 17500000),
                ("Bia lon", "Thùng", 10, 420000)], vat=8,
         kind="printed_line_error", decision="reject",
         note="Printed line amount is wrong (6 x 2,850,000 = 17,100,000, printed 17,500,000): "
              "a rule flags it; the reviewer returns it to the vendor."),
    dict(id="syn_10", vendor="anhduong", number="0000104", date="2026-12-16", style="slash",
         items=[("Giặt thảm văn phòng", "m2", 120, 25000),
                ("Vệ sinh kính mặt ngoài tòa nhà", "Lần", 1, 2200000)], vat=8,
         printed_total=5660000, kind="printed_total_error", decision="reject",
         note="Printed grand total is 44,000 too high: a rule flags it; returned to the vendor."),
    dict(id="syn_11", duplicate_of="syn_01", degrade="photo",
         kind="duplicate", decision="reject",
         note="The same invoice as syn_01, photographed again (tilt, blur, JPEG)."),
    dict(id="syn_12", duplicate_of="syn_07", degrade="noise",
         kind="duplicate", decision="reject",
         note="The same invoice as syn_07 re-scanned (noise, slight tilt)."),
    dict(id="syn_13", vendor="haiau", number="0000533", date="2027-02-15", style="slash",
         items=[("In danh thiếp", "Hộp", 20, 90000), ("In tờ rơi A5", "Tờ", 2000, 1200)],
         vat=10, kind="future_date", decision="reject",
         note="Dated in the future (vendor typo): flagged, returned to the vendor."),
    dict(id="syn_14", vendor="gocpho", number=None, date="2026-12-19", style="slash",
         items=[("Cà phê sữa đá", "Ly", 4, 29000), ("Trà đào", "Ly", 2, 35000),
                ("Bánh mì", "Cái", 3, 25000)], vat=None, receipt=True,
         kind="no_invoice_number",
         note="A café receipt with no invoice number and no VAT line: the number must stay null."),
    dict(id="syn_15", vendor="thanhdat", number="0000771", date="2026-12-17", style="slash",
         items=[("Phí giao hàng nội thành", "Đơn", 25, 30000),
                ("Phí lưu kho", "Ngày", 5, 150000)], vat=8,
         degrade="blur", kind="degraded", note="Blurred scan."),
    dict(id="syn_16", vendor="haiau", number="0000518", date="2026-12-11", style="words",
         items=[("In catalogue 20 trang", "Cuốn", 300, 18500),
                ("Thiết kế mẫu", "Lần", 1, 1500000)], vat=10,
         degrade="noise_skew", kind="degraded", note="Noisy, skewed scan."),
    dict(id="syn_17", vendor="phuongnam", number="0002367", date="2026-12-20", style="slash",
         items=[("Gia hạn tên miền .vn", "Năm", 1, 750000),
                ("Hosting doanh nghiệp", "Năm", 1, 3600000),
                ("Chứng chỉ SSL", "Năm", 1, 1200000)], vat=10,
         degrade="lowres", kind="degraded", note="Low-resolution image (420 px wide)."),
    dict(id="syn_18", vendor="minhan", number="0001825", date="2026-12-21", style="slash",
         items=[("Ghế xoay văn phòng", "Cái", 6, 1650000),
                ("Bàn làm việc 1m2", "Cái", 3, 2400000)], vat=10,
         degrade="skew", kind="degraded", note="Phone photo at a 4 degree angle; just under "
                                               "the approval threshold."),
    dict(id="syn_19", vendor="binhminh", number="0001219", date="2026-12-14", style="slash",
         items=[("Bánh trung thu hộp 4 cái", "Hộp", 50, 320000)], vat=8, discount_pct=5,
         kind="discount", note="Trade discount (chiết khấu 5%) before VAT."),
    dict(id="syn_20", vendor="thanhdat", number="0000790", date="2026-12-22", style="slash",
         items=[("Thuê xe tải 5 tấn", "Ngày", 10, 2300000)], vat=8,
         degrade="heavy", kind="degraded_high_amount",
         note="Blurred, noisy, low-resolution scan above the approval threshold."),
]


def vnd(n: float) -> str:
    """1250000 -> '1.250.000' (Vietnamese thousands separator)."""
    return f"{int(round(n)):,}".replace(",", ".")


def printed_date(iso: str, style: str) -> str:
    y, m, d = iso.split("-")
    if style == "words":
        return f"Ngày {d} tháng {m} năm {y}"
    return f"{d}/{m}/{y}"


def amounts(inv: dict) -> dict:
    """Printed values of an invoice: line amounts as printed, subtotal, discount, VAT, total."""
    lines = []
    for item in inv["items"]:
        desc, unit, qty, price = item[:4]
        printed = item[4] if len(item) > 4 else qty * price
        lines.append((desc, unit, qty, price, printed))
    subtotal = sum(line[4] for line in lines)
    discount = round(subtotal * inv.get("discount_pct", 0) / 100)
    vat = round((subtotal - discount) * inv["vat"] / 100) if inv.get("vat") is not None else None
    total = subtotal - discount + (vat or 0)
    return dict(lines=lines, subtotal=subtotal, discount=discount, vat=vat,
                total=inv.get("printed_total", total))


def label(inv: dict) -> dict:
    """Ground truth in the InvoiceData shape: what is PRINTED (docs/vn_labeling.md)."""
    a = amounts(inv)
    return {
        "vendor_name": VENDORS[inv["vendor"]][0],
        "invoice_number": inv["number"],
        "invoice_date": inv["date"],
        "line_items": [
            {"description": d, "quantity": q, "unit_price": p, "amount": amt}
            for d, _, q, p, amt in a["lines"]
        ],
        "subtotal": a["subtotal"],
        "discount_amount": a["discount"],
        "service_charge": 0,
        "tax_amount": a["vat"],
        "total_amount": a["total"],
    }


def draw(inv: dict) -> Image.Image:
    a = amounts(inv)
    name, tax_code = VENDORS[inv["vendor"]]
    rows = len(a["lines"])
    height = 860 + 50 * rows + (50 if a["discount"] else 0)
    img = Image.new("RGB", (WIDTH, height), "white")
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONT, 26)
    b = ImageFont.truetype(BOLD, 28)
    h = ImageFont.truetype(BOLD, 40)

    title = "PHIẾU THANH TOÁN" if inv.get("receipt") else "HÓA ĐƠN GIÁ TRỊ GIA TĂNG"
    d.text((WIDTH // 2, 50), title, font=h, fill="black", anchor="mm")
    sub = "(RECEIPT)" if inv.get("receipt") else "(VAT INVOICE)"
    d.text((WIDTH // 2, 95), f"{sub} - HÓA ĐƠN MẪU / SAMPLE", font=f, fill="black", anchor="mm")
    header = [("Đơn vị bán hàng (Seller):", name)]
    if tax_code:
        header.append(("Mã số thuế (Tax code):", tax_code))
    if inv["number"]:
        header += [("Ký hiệu (Serial):", "1C26TDM"), ("Số (No.):", inv["number"])]
    header += [("Ngày (Date):", printed_date(inv["date"], inv["style"])),
               ("Người mua (Buyer):", BUYER)]
    y = 145
    for key, value in header:
        d.text((60, y), key, font=f, fill="black")
        d.text((400, y), value, font=b if len(value) < 44 else f, fill="black")
        y += 44

    cols = [60, 130, 600, 700, 790, 990, 1180]
    heads = ["STT", "Tên hàng hóa, dịch vụ", "ĐVT", "SL", "Đơn giá", "Thành tiền"]
    y += 30
    top = y
    d.rectangle((cols[0], top, cols[-1], top + 50 * (rows + 1)), outline="black", width=2)
    for x in cols[1:-1]:
        d.line((x, top, x, top + 50 * (rows + 1)), fill="black", width=2)
    for i, text in enumerate(heads):
        d.text((cols[i] + 10, y + 12), text, font=b, fill="black")
    small = ImageFont.truetype(FONT, 22)
    for n, (desc, unit, qty, price, amt) in enumerate(a["lines"], 1):
        y += 50
        d.line((cols[0], y, cols[-1], y), fill="black", width=2)
        d.text((cols[0] + 10, y + 12), str(n), font=f, fill="black")
        d.text((cols[1] + 10, y + 14), desc, font=small if len(desc) > 30 else f, fill="black")
        d.text((cols[2] + 10, y + 12), unit, font=f, fill="black")
        d.text((cols[4] - 10, y + 12), vnd(qty), font=f, fill="black", anchor="ra")
        d.text((cols[5] - 10, y + 12), vnd(price), font=f, fill="black", anchor="ra")
        d.text((cols[6] - 10, y + 12), vnd(amt), font=f, fill="black", anchor="ra")

    y += 90
    totals = [("Cộng tiền hàng (Subtotal):", vnd(a["subtotal"]))]
    if a["discount"]:
        totals.append((f"Chiết khấu {inv['discount_pct']}% (Discount):", vnd(a["discount"])))
    if a["vat"] is not None:
        totals.append((f"Thuế suất GTGT {inv['vat']}% - Tiền thuế (VAT):", vnd(a["vat"])))
    totals.append(("Tổng cộng thanh toán (Total):", vnd(a["total"])))
    for key, value in totals:
        d.text((900, y), key, font=b, fill="black", anchor="ra")
        d.text((1180, y), value, font=b, fill="black", anchor="ra")
        y += 50
    return img


def degrade(img: Image.Image, how: str | None, rng: random.Random) -> Image.Image:
    """Simulate a phone photo or a bad scan. Deterministic for a given rng state."""
    if not how:
        return img

    def tilt(im, deg):
        return im.rotate(deg, resample=Image.BICUBIC, expand=True, fillcolor=(235, 235, 230))

    def noise(im, sigma):
        grain = Image.effect_noise(im.size, sigma).convert("RGB")
        return Image.blend(im, grain, 0.18)

    def shrink(im, width):
        small = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
        return small

    if how == "photo":
        img = tilt(img, 2.5 + rng.uniform(-0.3, 0.3)).filter(ImageFilter.GaussianBlur(1.2))
    elif how == "noise":
        img = noise(tilt(img, -1.5), 40)
    elif how == "blur":
        img = img.filter(ImageFilter.GaussianBlur(2.4))
    elif how == "noise_skew":
        img = noise(tilt(img, 3.0), 55)
    elif how == "lowres":
        img = shrink(img, 420)
    elif how == "skew":
        img = tilt(img, 4.0)
    elif how == "heavy":
        img = shrink(noise(img.filter(ImageFilter.GaussianBlur(1.6)), 50), 560)
    else:
        raise ValueError(f"unknown degradation {how!r}")
    return img


def main() -> None:
    rng = random.Random(SEED)
    OUT_DIR.mkdir(exist_ok=True)
    by_id = {inv["id"]: inv for inv in INVOICES}
    scenarios = []
    for inv in INVOICES:
        source = by_id[inv["duplicate_of"]] if "duplicate_of" in inv else inv
        img = degrade(draw(source), inv.get("degrade"), rng)
        if img.width > SAVE_WIDTH:
            img = img.resize((SAVE_WIDTH, round(img.height * SAVE_WIDTH / img.width)),
                             Image.LANCZOS)
        quality = 45 if inv.get("degrade") in ("photo", "heavy") else 80
        path = OUT_DIR / f"{inv['id']}.jpg"
        img.save(path, "JPEG", quality=quality, optimize=True)
        scenarios.append({
            "id": inv["id"],
            "image": str(path.relative_to(ROOT)),
            "kind": inv["kind"],
            "duplicate_of": inv.get("duplicate_of"),
            "degrade": inv.get("degrade"),
            "review_decision": inv.get("decision", "approve"),
            "note": inv["note"],
            "label": label(source),
        })
        print(f"{path.relative_to(ROOT)}  {img.width}x{img.height}  "
              f"{path.stat().st_size // 1024} KB  {inv['kind']}")
    SCENARIOS.write_text(json.dumps({
        "description": "Synthetic invoices for scripts/ops_simulate.py, drawn by "
                       "dify/samples/make_ops_samples.py. Fictitious companies; labels are what "
                       "is printed. review_decision is what the simulated reviewer does if the "
                       "invoice reaches the review form.",
        "seed": SEED,
        "invoices": scenarios,
    }, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {SCENARIOS.relative_to(ROOT)} ({len(scenarios)} invoices)")


if __name__ == "__main__":
    main()
