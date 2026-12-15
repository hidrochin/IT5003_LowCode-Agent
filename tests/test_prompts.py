import json

from src.prompts import EXTRACTION_PROMPT, PROMPT_VERSION, revision_prompt
from src.schema import InvoiceData, LineItem, RuleViolation
from src.validator import validate


def _record() -> InvoiceData:
    return InvoiceData(
        vendor_name="Cà phê Trung Nguyên",
        invoice_number="HD001",
        invoice_date="2026-12-15",
        line_items=[LineItem(description="Cà phê sữa đá", quantity=2, unit_price=25000, amount=45000)],
        subtotal=50000,
        tax_amount=5000,
        total_amount=55000,
    )


def test_prompt_version_and_extraction_prompt():
    assert PROMPT_VERSION == "v1"
    for phrase in ("YYYY-MM-DD", "DAY-FIRST", "1250000", "null", "diacritics", "total_amount"):
        assert phrase in EXTRACTION_PROMPT


def test_revision_prompt_contains_json_and_each_violation():
    record = _record()
    violations = validate(record)
    assert len(violations) >= 2  # line item math + subtotal sum
    prompt = revision_prompt(record, violations)

    assert record.model_dump_json(indent=2) in prompt
    for i, v in enumerate(violations, start=1):
        assert f"{i}. {v.message}" in prompt
        assert ", ".join(v.fields) in prompt
    # diacritics survive JSON rendering (not \u-escaped)
    assert "Cà phê sữa đá" in prompt


def test_revision_prompt_json_roundtrips():
    record = _record()
    v = RuleViolation(rule="date_format", fields=["invoice_date"], message="invoice_date 'x' bad.")
    prompt = revision_prompt(record, [v])
    start = prompt.index("{")
    end = prompt.index("\n}\n") + 2
    assert InvoiceData.model_validate(json.loads(prompt[start:end])) == record
    assert "ONLY" in prompt and "invent" in prompt
