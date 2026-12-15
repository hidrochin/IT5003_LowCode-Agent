"""Extraction and revision prompts. The prompts are the product: keep them plain and diffable.

Bump PROMPT_VERSION whenever the wording changes; it is recorded with every result, and the
prompt text is part of the response-cache key, so a change never reuses stale answers.
"""

from src.schema import InvoiceData, RuleViolation

PROMPT_VERSION = "v1"

EXTRACTION_PROMPT = """\
You are extracting data from a photo or scan of an invoice or receipt. The document is usually \
Vietnamese, sometimes Indonesian. Read it carefully and return one JSON object with these fields:

vendor_name, invoice_number, invoice_date, line_items (each: description, quantity, unit_price, \
amount), subtotal, discount_amount, service_charge, tax_amount, total_amount.

Rules:
1. Money is a plain number: no thousands separators, no currency symbols or words.
   - "1.250.000 VND" or "1.250.000đ" -> 1250000
   - Indonesian "25.000" or "25,000" -> 25000
   Separators in these documents group thousands; VND and IDR have no cents \
("25.000,00" -> 25000).
2. invoice_date is YYYY-MM-DD. Printed dates are DAY-FIRST: 15/12/2026 -> 2026-12-15, \
03/04/2026 -> 2026-04-03.
3. Use null for anything that is not printed on the document. Never invent or guess an invoice \
number, a date or a vendor name.
4. line_items: one entry per printed item, in printed order.
   - description: the item name as printed.
   - quantity: the printed quantity (null if none is printed).
   - amount: the line total as printed.
   - unit_price: only if a unit price is printed; otherwise null. Do not compute it.
5. subtotal: the printed sum before discount, service charge and tax (null if not printed).
6. discount_amount: total discount as a POSITIVE number (printed "-5.000" -> 5000); 0 if none.
7. service_charge: service fee or any other added charge; 0 if none.
8. tax_amount: VAT / tax (VAT, GTGT, thuế, PPN, PB1); null if not printed.
9. total_amount: the grand total payable (Tổng cộng, Tổng thanh toán, Total, Grand Total). It is \
NOT the cash tendered (Tiền khách đưa, Tunai, Cash) and NOT the change (Tiền thừa, Kembali, Change).
10. Copy text exactly as printed. Keep Vietnamese diacritics (e.g. "Cà phê sữa đá", not \
"Ca phe sua da").

Return only the JSON object, with no explanation.
"""


def revision_prompt(record: InvoiceData, violations: list[RuleViolation]) -> str:
    """Ask the model to fix only the fields implicated by concrete rule violations."""
    numbered = "\n".join(
        f"{i}. {v.message}\n   Fields to check: {', '.join(v.fields)}"
        for i, v in enumerate(violations, start=1)
    )
    return f"""\
You previously extracted this JSON from the attached invoice/receipt image:

{record.model_dump_json(indent=2)}

Automatic consistency checks found these problems:

{numbered}

Fix them:
1. Look at the image again, at exactly the fields listed above, and read those values carefully.
2. Change ONLY the listed fields. Copy every other field exactly as it is in the JSON above.
3. If the printed document itself is inconsistent (the printed numbers really do not add up), \
keep the printed values. Never invent or adjust numbers just to make the arithmetic work.
4. Follow the same conventions as before: money as plain numbers with no separators or currency \
(1.250.000 -> 1250000), dates as YYYY-MM-DD (printed dates are day-first), discount_amount as a \
positive number, null for anything not printed.

Return the full corrected JSON object, with no explanation.
"""
