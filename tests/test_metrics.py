import unicodedata

import pytest

from eval.metrics import (
    COUNT_KEY,
    MeanStd,
    PairedChange,
    Ratio,
    by_subset,
    cost_summary,
    critical_field_accuracy,
    expected_keys,
    field_accuracy,
    field_group,
    flagged_keys,
    invalid_rate,
    line_item_count_accuracy,
    mean_std,
    paired_change,
    paired_change_by_field,
    per_field_accuracy,
    restrict,
    score_record,
)
from src.schema import (
    CallStats,
    ExtractionResponse,
    GroundTruthRecord,
    InvoiceData,
    LineItem,
    RuleViolation,
)

ALL_SCALARS = [
    "vendor_name", "invoice_number", "invoice_date", "subtotal",
    "discount_amount", "service_charge", "tax_amount", "total_amount",
]


def vn_label() -> InvoiceData:
    return InvoiceData(
        vendor_name="Công ty TNHH Phú Mỹ",
        invoice_number="0001234",
        invoice_date="2026-12-15",
        line_items=[
            LineItem(description="Cà phê sữa", quantity=2, unit_price=25000, amount=50000),
            LineItem(description="Bánh mì", quantity=1, unit_price=20000, amount=20000),
        ],
        subtotal=70000,
        tax_amount=7000,
        total_amount=77000,
    )


def vn_gt() -> GroundTruthRecord:
    return GroundTruthRecord(
        id="vn_001", image="images/vn_001.jpg", subset="vn",
        labeled_fields=ALL_SCALARS + ["line_items"], label=vn_label(),
    )


def cord_gt() -> GroundTruthRecord:
    return GroundTruthRecord(
        id="cord_001", image="images/cord_001.png", subset="cord", tier="easy",
        labeled_fields=["subtotal", "tax_amount", "total_amount", "line_items"],
        label=InvoiceData(
            line_items=[LineItem(description="NASI GORENG", quantity=1, unit_price=25000,
                                 amount=25000)],
            subtotal=25000, tax_amount=2500, total_amount=27500,
        ),
    )


# ---------------------------------------------------------------- score_record


def test_perfect_prediction_all_true():
    gt = vn_gt()
    scores = score_record(vn_label(), gt)
    assert all(scores.values())
    assert list(scores) == expected_keys(gt)
    assert len(scores) == 8 + 2 * 4 + 1


def test_normalized_differences_count_as_correct():
    pred = vn_label().model_copy(update={
        "vendor_name": unicodedata.normalize("NFD", "  CÔNG TY TNHH   Phú Mỹ "),
    })
    assert score_record(pred, vn_gt())["vendor_name"] is True


def test_cord_labeled_fields_filtering():
    gt = cord_gt()
    # Model returns vendor/number/date: they must not be scored at all.
    pred = InvoiceData(
        vendor_name="Warung X", invoice_number="123", invoice_date="2026-01-01",
        line_items=[LineItem(description="nasi goreng", quantity=1, unit_price=25000,
                             amount=25000)],
        subtotal=25000, tax_amount=2500, total_amount=27500,
    )
    scores = score_record(pred, gt)
    for f in ("vendor_name", "invoice_number", "invoice_date", "discount_amount",
              "service_charge"):
        assert f not in scores
    assert set(scores) == {
        "subtotal", "tax_amount", "total_amount",
        "line_items[0].description", "line_items[0].quantity",
        "line_items[0].unit_price", "line_items[0].amount", COUNT_KEY,
    }
    assert all(scores.values())


def test_null_label_item_field_is_unlabeled():
    # CORD rarely prints unit prices: a derived unit price must not be scored as wrong
    gt = cord_gt()
    gt.label.line_items[0].unit_price = None
    pred = gt.label.model_copy(deep=True)
    pred.line_items[0].unit_price = 25000
    scores = score_record(pred, gt)
    assert "line_items[0].unit_price" not in scores
    assert "line_items[0].unit_price" not in expected_keys(gt)
    assert all(scores.values())


def test_no_line_items_label_emits_no_item_keys():
    gt = vn_gt().model_copy(update={"labeled_fields": ["total_amount"]})
    assert score_record(vn_label(), gt) == {"total_amount": True}


def test_unknown_labeled_field_raises():
    gt = vn_gt().model_copy(update={"labeled_fields": ["total"]})
    with pytest.raises(ValueError):
        score_record(vn_label(), gt)


def test_missing_predicted_item():
    pred = vn_label()
    pred.line_items = pred.line_items[:1]
    scores = score_record(pred, vn_gt())
    assert all(scores[f"line_items[0].{f}"] for f in
               ("description", "quantity", "unit_price", "amount"))
    assert not any(scores[f"line_items[1].{f}"] for f in
                   ("description", "quantity", "unit_price", "amount"))
    assert scores[COUNT_KEY] is False


def test_extra_predicted_item_only_affects_count():
    pred = vn_label()
    pred.line_items.append(LineItem(description="Trà đá", quantity=1, unit_price=5000,
                                    amount=5000))
    scores = score_record(pred, vn_gt())
    assert "line_items[2].description" not in scores
    assert scores[COUNT_KEY] is False
    assert all(v for k, v in scores.items() if k != COUNT_KEY)


def test_alignment_is_by_order():
    pred = vn_label()
    pred.line_items.reverse()
    scores = score_record(pred, vn_gt())
    assert scores["line_items[0].description"] is False
    assert scores["line_items[1].description"] is False
    assert scores[COUNT_KEY] is True


def test_failed_extraction_all_false():
    gt = vn_gt()
    scores = score_record(None, gt)
    assert list(scores) == expected_keys(gt)
    assert not any(scores.values())


def test_wrong_fields_detected():
    pred = vn_label().model_copy(update={"total_amount": 70000, "invoice_date": "2026-15-12"})
    scores = score_record(pred, vn_gt())
    assert scores["total_amount"] is False
    assert scores["invoice_date"] is False
    assert scores["subtotal"] is True


def test_zero_defaults_against_unprinted_charges():
    # Label has discount/service 0 (defaults); prediction also 0 -> correct.
    scores = score_record(InvoiceData(), vn_gt())
    assert scores["discount_amount"] is True
    assert scores["service_charge"] is True
    assert scores["total_amount"] is False


# ---------------------------------------------------------------- accuracy


def test_field_group():
    assert field_group("line_items[12].amount") == "line_items.amount"
    assert field_group("total_amount") == "total_amount"
    assert field_group(COUNT_KEY) == COUNT_KEY


def test_ratio():
    assert Ratio(3, 4).rate == 0.75
    assert Ratio(0, 0).rate is None
    assert str(Ratio(3, 4)) == "3/4 (75.0%)"
    assert str(Ratio(0, 0)) == "0/0 (n/a)"


def test_accuracy_aggregations():
    s1 = {"total_amount": True, "invoice_number": False, "vendor_name": True,
          "line_items[0].amount": True, "line_items[1].amount": False, COUNT_KEY: False}
    s2 = {"total_amount": False, "invoice_date": True,
          "line_items[0].amount": True, COUNT_KEY: True}
    scores = [s1, s2]

    # Count key excluded from overall accuracy: 5 of 8 field keys correct.
    assert field_accuracy(scores) == Ratio(5, 8)
    assert critical_field_accuracy(scores) == Ratio(2, 4)
    assert line_item_count_accuracy(scores) == Ratio(1, 2)
    per = per_field_accuracy(scores)
    assert per["line_items.amount"] == Ratio(2, 3)
    assert per["total_amount"] == Ratio(1, 2)
    assert per[COUNT_KEY] == Ratio(1, 2)
    assert "line_items[0].amount" not in per
    assert field_accuracy(scores, ["line_items.amount"]) == Ratio(2, 3)


def test_accuracy_empty():
    assert field_accuracy([]) == Ratio(0, 0)
    assert field_accuracy([]).rate is None
    assert critical_field_accuracy([{"subtotal": True}]).rate is None
    assert per_field_accuracy([]) == {}


# ---------------------------------------------------------------- paired metrics


def test_paired_change_hand_computed():
    baseline = [
        {"a_total": True, "subtotal": False, "tax_amount": False, COUNT_KEY: False},
        {"subtotal": True, "tax_amount": True, "total_amount": False},
    ]
    corrected = [
        {"a_total": True, "subtotal": True, "tax_amount": False, COUNT_KEY: True},
        {"subtotal": False, "tax_amount": True, "total_amount": True},
    ]
    # Wrong in baseline (count excluded): rec0 subtotal, tax; rec1 total -> 3; fixed: 2.
    # Right in baseline: rec0 a_total; rec1 subtotal, tax -> 3; broken: rec1 subtotal -> 1.
    result = paired_change(baseline, corrected)
    assert result.correction == Ratio(2, 3)
    assert result.regression == Ratio(1, 3)


def test_paired_change_by_mapping_and_field():
    baseline = {"r1": {"total_amount": False, "subtotal": True},
                "r2": {"total_amount": False, "subtotal": True}}
    corrected = {"r2": {"total_amount": True, "subtotal": False},
                 "r1": {"total_amount": True, "subtotal": True}}
    result = paired_change(baseline, corrected)
    assert result.correction == Ratio(2, 2)
    assert result.regression == Ratio(1, 2)
    by_field = paired_change_by_field(baseline, corrected)
    assert by_field["total_amount"].correction == Ratio(2, 2)
    assert by_field["total_amount"].regression == Ratio(0, 0)
    assert by_field["subtotal"].regression == Ratio(1, 2)


def test_paired_change_groups_line_items():
    baseline = [{"line_items[0].amount": False, "line_items[1].amount": True, COUNT_KEY: False}]
    corrected = [{"line_items[0].amount": True, "line_items[1].amount": True, COUNT_KEY: True}]
    by_field = paired_change_by_field(baseline, corrected)
    assert set(by_field) == {"line_items.amount", COUNT_KEY}
    assert by_field["line_items.amount"].correction == Ratio(1, 1)
    assert by_field[COUNT_KEY].correction == Ratio(1, 1)


def test_paired_change_zero_denominators():
    all_right = [{"total_amount": True}]
    result = paired_change(all_right, all_right)
    assert result.correction == Ratio(0, 0) and result.correction.rate is None
    assert result.regression == Ratio(0, 1) and result.regression.rate == 0.0
    empty = paired_change([], [])
    assert empty.correction.rate is None and empty.regression.rate is None


def test_paired_change_misalignment_errors():
    with pytest.raises(ValueError):
        paired_change([{"a": True}], [])
    with pytest.raises(ValueError):
        paired_change([{"total_amount": True}], [{"subtotal": True}])
    with pytest.raises(ValueError):
        paired_change({"r1": {}}, {"r2": {}})
    with pytest.raises(TypeError):
        paired_change([{}], {"r1": {}})


def test_paired_change_on_scored_records():
    gt = vn_gt()
    baseline_pred = vn_label().model_copy(update={"total_amount": 70000})
    corrected_pred = vn_label().model_copy(update={"subtotal": 77000})  # fixes one, breaks one
    result = paired_change([score_record(baseline_pred, gt)],
                           [score_record(corrected_pred, gt)])
    assert result.correction == Ratio(1, 1)
    assert result.regression == Ratio(1, 15)  # 16 field keys, 1 wrong in baseline


# ---------------------------------------------------------------- validity, cost, runs


def _response(rules: list[str]) -> ExtractionResponse:
    return ExtractionResponse(
        data=InvoiceData(), is_valid=not rules, confidence_score=1.0, iterations_used=0,
        validation_errors=[RuleViolation(rule=r, fields=[], message="") for r in rules],
    )


def test_invalid_rate():
    responses = [_response([]), _response(["grand_total"]), _response(["date_format"]),
                 _response(["line_item_math", "subtotal_sum"]), None]
    assert invalid_rate(responses) == Ratio(4, 5)  # the failure counts as invalid
    math_rules = ["line_item_math", "subtotal_sum", "grand_total"]
    # with a rule filter the failure stays in the denominator but is not invalid
    assert invalid_rate(responses, math_rules) == Ratio(2, 5)
    assert invalid_rate(responses, ["date_format"]) == Ratio(1, 5)
    assert invalid_rate([None], ["date_format"]) == Ratio(0, 1)
    assert invalid_rate([None]) == Ratio(1, 1)
    assert invalid_rate([]).rate is None


def _violation(*paths: str) -> RuleViolation:
    return RuleViolation(rule="grand_total", fields=list(paths), message="")


def test_flagged_keys_maps_paths_to_score_keys():
    keys = expected_keys(vn_gt())
    assert flagged_keys([_violation("total_amount", "tax_amount")], keys) == {
        "total_amount", "tax_amount",
    }
    assert flagged_keys([_violation("line_items[1].amount")], keys) == {"line_items[1].amount"}
    whole = flagged_keys([_violation("subtotal", "line_items")], keys)
    assert whole == {"subtotal", COUNT_KEY} | {k for k in keys if k.startswith("line_items[")}
    assert flagged_keys([], keys) == set()


def test_flagged_keys_drops_unlabeled_and_rejects_unknown_paths():
    keys = expected_keys(cord_gt())  # no vendor/number/date/discount/service labels
    flagged = flagged_keys([_violation("invoice_date", "discount_amount", "total_amount")], keys)
    assert flagged == {"total_amount"}
    assert flagged_keys([_violation("line_items[9].amount")], keys) == set()  # no such item
    with pytest.raises(ValueError, match="bogus"):
        flagged_keys([_violation("bogus")], keys)
    with pytest.raises(ValueError):
        flagged_keys([_violation("line_items[0].colour")], keys)


def test_restrict_then_paired_change():
    base = {"total_amount": False, "subtotal": True, "vendor_name": True}
    corr = {"total_amount": True, "subtotal": False, "vendor_name": True}
    flagged = {"total_amount", "subtotal"}
    assert restrict(base, flagged) == {"total_amount": False, "subtotal": True}
    on_flagged = paired_change([restrict(base, flagged)], [restrict(corr, flagged)])
    assert on_flagged == PairedChange(correction=Ratio(1, 1), regression=Ratio(1, 1))
    unflagged = set(base) - flagged
    off = paired_change([restrict(base, unflagged)], [restrict(corr, unflagged)])
    assert off.regression == Ratio(0, 1)


def test_cost_summary():
    stats = [CallStats(calls=1, prompt_tokens=1000, completion_tokens=200, latency_s=2.0),
             CallStats(calls=3, prompt_tokens=3000, completion_tokens=600, latency_s=7.0)]
    s = cost_summary(stats)
    assert s.n == 2
    assert s.mean_calls == 2.0
    assert s.mean_prompt_tokens == 2000.0
    assert s.mean_completion_tokens == 400.0
    assert s.mean_total_tokens == 2400.0
    assert s.mean_latency_s == 4.5
    empty = cost_summary([])
    assert empty.n == 0 and empty.mean_calls is None


def test_by_subset():
    gts = [vn_gt(), cord_gt(), vn_gt()]
    out = by_subset(gts, ["a", "b", "c"])
    assert out == {"all": ["a", "b", "c"], "vn": ["a", "c"], "cord": ["b"]}
    assert by_subset([], []) == {"all": [], "vn": [], "cord": []}
    with pytest.raises(ValueError):
        by_subset(gts, ["a"])


def test_mean_std():
    r = mean_std([0.5, 0.7, 0.6])
    assert r.mean == pytest.approx(0.6)
    assert r.std == pytest.approx(0.1)
    assert r.n == 3
    assert mean_std([Ratio(1, 2), Ratio(0, 0), None, 0.7]) == MeanStd(
        mean=pytest.approx(0.6), std=pytest.approx(0.1414213562), n=2)
    assert mean_std([0.8]) == MeanStd(0.8, None, 1)
    assert mean_std([]) == MeanStd(None, None, 0)
