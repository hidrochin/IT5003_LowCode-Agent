"""Draw the synthetic demo invoice dify/samples/sample_vat_invoice.png.

A fictitious Vietnamese VAT invoice (no real company, no real data) whose total, 24,750,000 VND,
is above the default APPROVAL_THRESHOLD (20,000,000), so the workflow sends it to the manager.
Uploading it a second time is a duplicate (same vendor and invoice number), which sends it to the
reviewer. Run: uv run python dify/samples/make_sample.py
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).with_name("sample_vat_invoice.png")
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"

ITEMS = [
    ("1", "Máy in laser A4 (mẫu MX-400)", "Cái", "5", "4.000.000", "20.000.000"),
    ("2", "Hộp mực in MX-400", "Hộp", "2", "1.250.000", "2.500.000"),
]


def main() -> None:
    img = Image.new("RGB", (1240, 1000), "white")
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONT, 26)
    b = ImageFont.truetype(BOLD, 28)
    h = ImageFont.truetype(BOLD, 40)

    d.text((620, 50), "HÓA ĐƠN GIÁ TRỊ GIA TĂNG", font=h, fill="black", anchor="mm")
    d.text((620, 95), "(VAT INVOICE) - HÓA ĐƠN MẪU / SAMPLE", font=f, fill="black", anchor="mm")
    y = 150
    for label, value in [
        ("Đơn vị bán hàng (Seller):", "CÔNG TY TNHH THIẾT BỊ VĂN PHÒNG MINH AN"),
        ("Mã số thuế (Tax code):", "0109999999"),
        ("Số (No.):", "0001234"),
        ("Ngày (Date):", "15/12/2026"),
        ("Người mua (Buyer):", "CÔNG TY CỔ PHẦN DEMO"),
    ]:
        d.text((60, y), label, font=f, fill="black")
        d.text((420, y), value, font=b, fill="black")
        y += 45

    cols = [60, 130, 560, 680, 780, 990, 1180]
    heads = ["STT", "Tên hàng hóa, dịch vụ", "ĐVT", "SL", "Đơn giá", "Thành tiền"]
    y = 420
    d.rectangle((cols[0], y, cols[-1], y + 50 * (len(ITEMS) + 1)), outline="black", width=2)
    for x in cols[1:-1]:
        d.line((x, y, x, y + 50 * (len(ITEMS) + 1)), fill="black", width=2)
    for i, text in enumerate(heads):
        d.text((cols[i] + 10, y + 12), text, font=b, fill="black")
    for row in ITEMS:
        y += 50
        d.line((cols[0], y, cols[-1], y), fill="black", width=2)
        for i, text in enumerate(row):
            if i >= 4:
                d.text((cols[i + 1] - 10, y + 12), text, font=f, fill="black", anchor="ra")
            else:
                d.text((cols[i] + 10, y + 12), text, font=f, fill="black")

    y += 90
    for label, value in [
        ("Cộng tiền hàng (Subtotal):", "22.500.000"),
        ("Thuế suất GTGT 10% - Tiền thuế (VAT):", "2.250.000"),
        ("Tổng cộng thanh toán (Total):", "24.750.000"),
    ]:
        d.text((900, y), label, font=b, fill="black", anchor="ra")
        d.text((1180, y), value, font=b, fill="black", anchor="ra")
        y += 50
    d.text((60, y + 30), "Số tiền viết bằng chữ: Hai mươi bốn triệu bảy trăm năm mươi nghìn đồng.",
           font=f, fill="black")
    img.save(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
