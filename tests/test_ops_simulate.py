import json

from scripts import ops_simulate as ops
from src.schema import InvoiceData
from src.validator import validate


def _gt(label: dict, labeled=None):
    item = {"id": "x", "subset": "synthetic", "image": "x.jpg", "duplicate_of": None,
            "gt": {"id": "x", "image": "x.jpg", "subset": "synthetic",
                   "labeled_fields": labeled or [*ops.SCALAR_FIELDS, "line_items"],
                   "label": label}}
    return ops.ground_truth(item)


LABEL = {
    "vendor_name": "CÔNG TY DEMO", "invoice_number": "0000412", "invoice_date": "2026-12-02",
    "line_items": [{"description": "Giấy A4", "quantity": 10, "unit_price": 65000,
                    "amount": 650000}],
    "subtotal": 650000, "discount_amount": 0, "service_charge": 0, "tax_amount": 65000,
    "total_amount": 715000,
}


def _defaults(**over):
    d = {"vendor_name": "CÔNG TY DEMO", "invoice_number": "0000412",
         "invoice_date": "2026-12-02", "subtotal": "650000", "discount_amount": "0",
         "service_charge": "0", "tax_amount": "65000", "total_amount": "715000",
         "line_items": json.dumps(LABEL["line_items"], ensure_ascii=False), "note": ""}
    d.update(over)
    return d


def test_reviewer_keeps_correct_values():
    inputs, corrected = ops.reviewer_inputs(_defaults(), _gt(LABEL))
    assert corrected == []
    assert inputs == _defaults()


def test_reviewer_corrects_wrong_fields_only():
    wrong_items = json.dumps([{"description": "Giấy A4", "quantity": 10, "unit_price": 65000,
                               "amount": 560000}])
    inputs, corrected = ops.reviewer_inputs(
        _defaults(invoice_number="412", total_amount="715.000", tax_amount="56000",
                  line_items=wrong_items), _gt(LABEL))
    # "715.000" is Vietnamese thousands: equal after normalization, so not corrected
    assert corrected == ["invoice_number", "tax_amount", "line_items"]
    assert inputs["invoice_number"] == "0000412"
    assert inputs["tax_amount"] == "65000"
    assert inputs["total_amount"] == "715.000"
    assert json.loads(inputs["line_items"])[0]["amount"] == 650000


def test_reviewer_nulls_an_invented_number_and_skips_unlabeled_fields():
    label = {**LABEL, "invoice_number": None}
    inputs, corrected = ops.reviewer_inputs(_defaults(), _gt(label))
    assert corrected == ["invoice_number"] and inputs["invoice_number"] == ""
    # CORD-like: only amounts labeled; a wrong vendor is not the reviewer's ground truth
    inputs, corrected = ops.reviewer_inputs(
        _defaults(vendor_name="X"), _gt(LABEL, labeled=["total_amount", "line_items"]))
    assert corrected == [] and inputs["vendor_name"] == "X"


def test_reviewer_keeps_extracted_values_the_label_does_not_have():
    label = {**LABEL, "line_items": [{"description": "Giấy A4", "quantity": None,
                                      "unit_price": None, "amount": 650000}]}
    extracted = json.dumps([{"description": "Giay", "quantity": 10, "unit_price": 65000,
                             "amount": 650000}, {"description": "extra", "quantity": 1,
                                                 "unit_price": 0, "amount": 0}])
    inputs, corrected = ops.reviewer_inputs(_defaults(line_items=extracted), _gt(label))
    assert corrected == ["line_items"]
    assert json.loads(inputs["line_items"]) == [
        {"description": "Giấy A4", "quantity": 10, "unit_price": 65000, "amount": 650000}]


def test_manager_rejects_only_duplicates():
    assert ops.manager_action([{"code": "high_amount"}]) == "approve"
    assert ops.manager_action([{"code": "high_amount"}, {"code": "duplicate"}]) == "reject"


def test_batch_order_is_fixed_and_duplicates_follow_originals():
    batch = ops.load_batch()
    assert [i["id"] for i in batch] == [i["id"] for i in ops.load_batch()]
    assert sum(i["subset"] == "cord" for i in batch) == 30
    assert sum(i["subset"] == "synthetic" for i in batch) == 20
    pos = {i["id"]: n for n, i in enumerate(batch)}
    dups = [i for i in batch if i["duplicate_of"]]
    assert dups and all(pos[i["id"]] > pos[i["duplicate_of"]] for i in dups)
    assert not any(i["image"].startswith("data/local") for i in batch)


def test_synthetic_labels_break_rules_only_where_the_scenario_says():
    scenarios = json.loads(ops.SCENARIOS.read_text())["invoices"]
    for s in scenarios:
        rules = {v.rule for v in validate(InvoiceData.model_validate(s["label"]))}
        if s["kind"] == "printed_line_error":
            assert "line_item_math" in rules, s["id"]
        elif s["kind"] == "printed_total_error":
            assert rules == {"grand_total"}, s["id"]
        else:
            assert rules == set(), (s["id"], rules)
        assert "DEMO" in s["label"]["vendor_name"]
        assert (ops.ROOT / s["image"]).is_file()


def _row(id, subset, forms, first, final, wrong=(), crit=(), dup_of=None, flags=()):
    return {"id": id, "subset": subset, "kind": "k", "duplicate_of": dup_of, "forms": forms,
            "decisions": [], "first_status": first, "final_status": final,
            "flags": list(flags), "review_changed": ["total_amount"] if "review" in forms else [],
            "wrong_final": list(wrong), "wrong_extracted": list(wrong),
            "wrong_final_critical": list(crit),
            "wrong_final_money": [w for w in wrong if w == "total_amount"], "keys": 10,
            "calls": 1, "prompt_tokens": 100, "completion_tokens": 50, "model_latency_s": 5.0,
            "machine_s": 6.0}


def test_summary_counts_escaped_errors_on_unreviewed_approvals():
    rows = [
        _row("a", "cord", [], "auto_approved", "auto_approved"),
        _row("b", "cord", [], "auto_approved", "auto_approved", wrong=["total_amount"],
             crit=["total_amount"]),
        _row("c", "synthetic", ["manager"], "pending_approval", "reviewed",
             wrong=["invoice_number"], crit=["invoice_number"]),
        _row("d", "synthetic", ["review"], "needs_review", "reviewed", wrong=["vendor_name"]),
        _row("e", "synthetic", ["review"], "needs_review", "rejected", dup_of="x",
             flags=["duplicate"]),
        {"id": "f", "subset": "cord", "kind": "cord", "duplicate_of": None, "forms": [],
         "error": "boom"},
    ]
    s = ops.summarize(rows)
    assert s["all"]["straight_through"] == {"n": 2, "d": 5, "rate": 0.4}
    # a, b auto + c manager-only = 3 approved without review; b and c are wrong
    assert s["all"]["escaped_any_field"] == {"n": 2, "d": 3, "rate": 0.6667}
    assert s["all"]["escaped_critical"]["n"] == 2
    assert s["cord"]["escaped_money"] == {"n": 1, "d": 2, "rate": 0.5}
    assert s["duplicates"] == {"resubmitted": 1, "flagged": 1, "rejected": 1, "false_flags": 0}
    assert s["errors"] == [{"id": "f", "error": "boom"}]
    assert set(s["paths"]) == {"auto", "manager", "review"}
    md = ops.markdown(s, rows, {"started": "t0", "finished": "t1", "app": "A"})
    assert "Straight-through" in md and "ERROR" in md
