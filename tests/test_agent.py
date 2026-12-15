"""Tests for the self-correction loop (src/agent.py), with a scripted fake LLM client."""

import pytest

from src.agent import merge_flagged, nulled_fields, self_correct, single_pass
from src.llm import ExtractionError
from src.prompts import EXTRACTION_PROMPT
from src.schema import CallStats, InvoiceData, LineItem
from src.validator import validate

IMAGES = [b"fake-jpeg-bytes"]
STATS = CallStats(calls=1, prompt_tokens=100, completion_tokens=50, latency_s=2.0)


class FakeClient:
    """Returns (or raises) scripted results in order and records every call."""

    def __init__(self, *results):
        self.results = list(results)
        self.calls: list[tuple[str, list[bytes], type, int]] = []

    def extract(self, prompt, images, schema, run_id=0):
        self.calls.append((prompt, images, schema, run_id))
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result, STATS


def make_invoice(**overrides) -> InvoiceData:
    """A clean, rule-consistent record; override fields to break specific rules."""
    base = dict(
        vendor_name="Quán Cơm Bà Ba",
        invoice_number="HD-001",
        invoice_date="2026-12-15",
        line_items=[
            LineItem(description="Cơm tấm", quantity=2, unit_price=40000, amount=80000),
            LineItem(description="Trà đá", quantity=1, unit_price=20000, amount=20000),
        ],
        subtotal=100000,
        tax_amount=10000,
        total_amount=110000,
    )
    base.update(overrides)
    return InvoiceData(**base)


def items(*amounts) -> list[LineItem]:
    return [LineItem(description=f"item {i}", quantity=1, unit_price=a, amount=a)
            for i, a in enumerate(amounts)]


# ---------------------------------------------------------------- single pass


def test_single_pass_one_call_and_metadata():
    bad = make_invoice(total_amount=999)
    client = FakeClient(bad)
    resp = single_pass(IMAGES, client, run_id=3)
    assert client.calls == [(EXTRACTION_PROMPT, IMAGES, InvoiceData, 3)]
    assert resp.iterations_used == 0
    assert not resp.is_valid
    assert resp.confidence_score == 0.75
    assert [v.rule for v in resp.validation_errors] == ["grand_total"]
    assert resp.stats == STATS


def test_first_call_of_self_correct_equals_single_pass_call():
    bad = make_invoice(total_amount=999)
    a, b = FakeClient(bad), FakeClient(bad, make_invoice())
    single_pass(IMAGES, a, run_id=2)
    self_correct(IMAGES, b, run_id=2)
    assert b.calls[0] == a.calls[0]


@pytest.mark.parametrize("fn", [single_pass, self_correct])
def test_first_call_failure_propagates(fn):
    client = FakeClient(ExtractionError("bad json", stats=STATS))
    with pytest.raises(ExtractionError):
        fn(IMAGES, client)


# ---------------------------------------------------------------- loop


def test_early_exit_when_first_pass_is_valid():
    client = FakeClient(make_invoice())
    resp = self_correct(IMAGES, client)
    assert len(client.calls) == 1
    assert resp.is_valid and resp.confidence_score == 1.0
    assert resp.iterations_used == 0 and resp.correction_log == []
    assert resp.stats == STATS


def test_accepted_revision_reaching_zero_violations():
    client = FakeClient(make_invoice(total_amount=999), make_invoice())
    resp = self_correct(IMAGES, client, run_id=1)
    assert len(client.calls) == 2
    prompt, _, schema, run_id = client.calls[1]
    assert prompt != EXTRACTION_PROMPT and "999" in prompt
    assert schema is InvoiceData and run_id == 1
    assert resp.data == make_invoice()
    assert resp.is_valid and resp.confidence_score == 1.0 and resp.validation_errors == []
    assert resp.iterations_used == 1
    (step,) = resp.correction_log
    assert (step.iteration, step.violations_before, step.violations_after, step.accepted) == (
        1, 1, 0, True,
    )
    assert step.changed_fields == ["total_amount"]
    assert resp.stats.calls == 2 and resp.stats.prompt_tokens == 200
    assert resp.stats.latency_s == pytest.approx(4.0)


def test_equal_violation_count_is_rejected_and_loop_stops():
    first = make_invoice(total_amount=999)
    client = FakeClient(first, make_invoice(total_amount=888), make_invoice())
    resp = self_correct(IMAGES, client)
    assert len(client.calls) == 2  # stopped after the rejection; third result never requested
    assert resp.data == first
    assert resp.iterations_used == 1
    (step,) = resp.correction_log
    assert step.violations_before == step.violations_after == 1
    assert not step.accepted
    assert step.changed_fields == ["total_amount"]
    assert resp.stats.calls == 2


def test_max_revisions_respected():
    # 3 violations (date + 2 line items), each revision fixes one.
    bad_items = [
        LineItem(description="a", quantity=2, unit_price=40000, amount=1),
        LineItem(description="b", quantity=1, unit_price=20000, amount=2),
    ]
    first = make_invoice(invoice_date="15/12/2026", line_items=bad_items, subtotal=None,
                         tax_amount=0, total_amount=3)
    second = first.model_copy(update={"invoice_date": "2026-12-15"})
    third = second.model_copy(deep=True)
    third.line_items[0].amount = 80000
    client = FakeClient(first, second, third, make_invoice())
    resp = self_correct(IMAGES, client, max_revisions=2)
    assert len(client.calls) == 3
    assert [s.accepted for s in resp.correction_log] == [True, True]
    assert [(s.violations_before, s.violations_after) for s in resp.correction_log] == [
        (3, 2), (2, 1),
    ]
    assert resp.correction_log[1].changed_fields == ["line_items[0].amount"]
    assert resp.iterations_used == 2
    assert not resp.is_valid and resp.confidence_score == 0.75
    assert len(resp.validation_errors) == len(validate(resp.data)) == 1


def test_revision_parse_failure_keeps_best_and_sums_stats():
    first = make_invoice(total_amount=999)
    failed = CallStats(calls=1, prompt_tokens=7, completion_tokens=3, latency_s=1.5)
    client = FakeClient(first, ExtractionError("bad json", stats=failed))
    resp = self_correct(IMAGES, client)
    assert resp.data == first
    assert resp.iterations_used == 1
    (step,) = resp.correction_log
    assert step.violations_after is None and not step.accepted and step.changed_fields == []
    assert resp.stats == STATS + failed


def test_revision_cannot_change_unflagged_fields():
    first = make_invoice(total_amount=999)
    revised = make_invoice(vendor_name="Invented Vendor")  # fixes total, also touches vendor
    resp = self_correct(IMAGES, FakeClient(first, revised))
    assert resp.data.total_amount == 110000
    assert resp.data.vendor_name == "Quán Cơm Bà Ba"
    assert resp.correction_log[0].changed_fields == ["total_amount"]


# ---------------------------------------------------------------- merge_flagged


def test_merge_scalar_only_flagged():
    original = make_invoice(total_amount=999, tax_amount=5)
    revised = make_invoice(vendor_name="X", invoice_number="Y")
    merged = merge_flagged(original, revised, ["total_amount"])
    assert merged.total_amount == 110000
    assert merged.tax_amount == 5
    assert (merged.vendor_name, merged.invoice_number) == ("Quán Cơm Bà Ba", "HD-001")


def test_merge_item_field_per_field():
    original = make_invoice(line_items=items(10, 20))
    revised = make_invoice(line_items=items(11, 22))
    revised.line_items[1].description = "renamed"
    merged = merge_flagged(original, revised, ["line_items[1].amount"])
    assert [it.amount for it in merged.line_items] == [10, 22]
    assert [it.unit_price for it in merged.line_items] == [10, 20]
    assert merged.line_items[1].description == "item 1"


def test_merge_whole_list_when_line_items_flagged():
    original = make_invoice(line_items=items(10, 20))
    revised = make_invoice(line_items=items(1, 2, 3))
    merged = merge_flagged(original, revised, ["subtotal", "line_items", "line_items[0].amount"])
    assert merged.line_items == revised.line_items
    assert merged.subtotal == revised.subtotal


def test_merge_ignores_count_change_when_only_item_fields_flagged():
    original = make_invoice(line_items=items(10, 20, 30))
    revised = make_invoice(line_items=items(11, 22))
    merged = merge_flagged(
        original, revised, ["line_items[1].amount", "line_items[2].amount"]
    )
    assert [it.amount for it in merged.line_items] == [10, 22, 30]


def test_merge_does_not_mutate_inputs():
    original = make_invoice(line_items=items(10, 20))
    revised = make_invoice(line_items=items(11, 22), total_amount=1)
    before_o, before_r = original.model_copy(deep=True), revised.model_copy(deep=True)
    merged = merge_flagged(original, revised, ["line_items[0].amount", "total_amount"])
    merged.line_items[1].amount = -1
    assert original == before_o and revised == before_r
    assert merged is not original


def test_merge_rejects_unknown_path():
    with pytest.raises(ValueError):
        merge_flagged(make_invoice(), make_invoice(), ["no_such_field"])


def test_merge_line_items_same_count_takes_numbers_keeps_descriptions():
    original = make_invoice(line_items=items(10, 20))
    revised = make_invoice(line_items=items(11, 22))
    revised.line_items[0].description = "renamed by the model"
    revised.line_items[1].quantity = 3
    merged = merge_flagged(original, revised, ["subtotal", "line_items"])
    assert [it.description for it in merged.line_items] == ["item 0", "item 1"]
    assert [(it.quantity, it.unit_price, it.amount) for it in merged.line_items] == [
        (1, 11, 11), (3, 22, 22),
    ]


def test_line_items_flag_same_count_reports_item_paths():
    first = make_invoice(line_items=items(10, 20), subtotal=100000)  # subtotal_sum violation
    revised = make_invoice(line_items=items(40000, 60000))
    revised.line_items[1].description = "renamed by the model"
    resp = self_correct(IMAGES, FakeClient(first, revised))
    step = resp.correction_log[0]
    assert step.accepted
    assert step.changed_fields == [
        "line_items[0].unit_price", "line_items[0].amount",
        "line_items[1].unit_price", "line_items[1].amount",
    ]
    assert resp.data.line_items[1].description == "item 1"
    assert resp.is_valid


def test_line_items_flag_count_change_replaces_list_and_reports_line_items():
    first = make_invoice(line_items=items(10, 20), subtotal=100000)  # subtotal_sum violation
    revised = make_invoice(line_items=items(30000, 30000, 40000))
    resp = self_correct(IMAGES, FakeClient(first, revised))
    step = resp.correction_log[0]
    assert step.accepted
    assert step.changed_fields == ["line_items"]
    assert resp.data.line_items == revised.line_items
    assert resp.is_valid


# ---------------------------------------------------------------- null escape


def test_nulling_subtotal_to_skip_rules_is_rejected():
    # subtotal_sum and grand_total both fire; a null subtotal would make both rules skip.
    first = make_invoice(line_items=items(10, 20), subtotal=100000, total_amount=999)
    assert len(validate(first)) == 2
    revised = first.model_copy(update={"subtotal": None})
    resp = self_correct(IMAGES, FakeClient(first, revised, make_invoice()))
    assert len(resp.correction_log) == 1  # stopped like any rejection
    step = resp.correction_log[0]
    assert (step.violations_before, step.violations_after, step.accepted) == (2, 0, False)
    assert "subtotal" in step.changed_fields
    assert resp.data == first and not resp.is_valid


def test_nulling_unit_price_to_skip_line_item_math_is_rejected():
    bad = [
        LineItem(description="a", quantity=2, unit_price=40000, amount=90000),
        LineItem(description="b", quantity=1, unit_price=20000, amount=20000),
    ]
    first = make_invoice(line_items=bad, subtotal=None)
    assert [v.rule for v in validate(first)] == ["line_item_math"]
    revised = first.model_copy(deep=True)
    revised.line_items[0].unit_price = None
    resp = self_correct(IMAGES, FakeClient(first, revised))
    step = resp.correction_log[0]
    assert (step.violations_after, step.accepted) == (0, False)
    assert step.changed_fields == ["line_items[0].unit_price"]
    assert resp.data == first


def test_nulled_fields_detects_emptied_or_amountless_replaced_list():
    before = make_invoice(line_items=items(10, 20))
    assert nulled_fields(before, make_invoice(line_items=[])) == ["line_items"]
    amountless = items(10, 20, 30)
    amountless[2].amount = None
    assert nulled_fields(before, make_invoice(line_items=amountless)) == ["line_items"]
    assert nulled_fields(before, make_invoice(line_items=items(1, 2, 3))) == []
    assert nulled_fields(before, make_invoice(line_items=items(10, 20), tax_amount=None)) == [
        "tax_amount"
    ]
