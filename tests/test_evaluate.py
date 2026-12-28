"""Benchmark harness tests: fake mode functions over a hand-built dataset, no model, no agent.

Scenario (2 runs; vn records have 16 field keys, cord records 7):

    run 0  vn_001    sp total wrong, grand_total   sc fixed, valid (1 rev accepted)
           vn_002    sp right, grand_total flagged sc subtotal broken, valid (1 rev accepted)
           cord_001  both arms: ExtractionError
           cord_002  both right, valid
           cord_003  sp item 1 amount wrong          sc fixed, valid (1 rev accepted)
    run 1  vn_001    sp total wrong, grand_total   sc unchanged (1 rev rejected)
           vn_002    sp right, date_format         sc unchanged (1 rev failed)
           cord_001  both right, valid
           cord_002  both right, valid
           cord_003  sp item 1 amount wrong (2 viol) sc fixed (2 revs accepted)
"""

import json
import math
import struct
import zlib

import pytest

from eval import common
from eval import evaluate as ev
from eval.evaluate import (
    RecordResult,
    execute,
    make_config,
    rebuild_report,
    run_benchmark,
    summarize,
)
from src.llm import ExtractionError, LLMConfig
from src.schema import (
    CallStats,
    CorrectionStep,
    ExtractionResponse,
    GroundTruthRecord,
    InvoiceData,
    LineItem,
    RuleViolation,
)

VN_FIELDS = [
    "vendor_name",
    "invoice_number",
    "invoice_date",
    "subtotal",
    "discount_amount",
    "service_charge",
    "tax_amount",
    "total_amount",
    "line_items",
]
CORD_FIELDS = ["discount_amount", "service_charge", "total_amount", "line_items"]


def vn_record(rid: str) -> GroundTruthRecord:
    label = InvoiceData(
        vendor_name="Quán Phở Hà Nội",
        invoice_number="0001234",
        invoice_date="2026-12-15",
        line_items=[
            LineItem(description="Phở bò", quantity=2, unit_price=50000, amount=100000),
            LineItem(description="Trà đá", quantity=1, unit_price=5000, amount=5000),
        ],
        subtotal=105000,
        tax_amount=8400,
        total_amount=113400,
    )
    return GroundTruthRecord(
        id=rid, image=f"images/{rid}.png", subset="vn", labeled_fields=VN_FIELDS, label=label
    )


def cord_record(rid: str, tier: str) -> GroundTruthRecord:
    label = InvoiceData(
        line_items=[
            LineItem(description="NASI GORENG", amount=25000),
            LineItem(description="ES TEH", amount=5000),
        ],
        total_amount=30000,
    )
    return GroundTruthRecord(
        id=rid,
        image=f"images/{rid}.png",
        subset="cord",
        tier=tier,
        labeled_fields=CORD_FIELDS,
        label=label,
    )


RECORDS = [
    vn_record("vn_001"),
    vn_record("vn_002"),
    cord_record("cord_001", "easy"),
    cord_record("cord_002", "easy"),
    cord_record("cord_003", "hard"),
]
GT = {r.id: r for r in RECORDS}

SP_STATS = CallStats(calls=1, prompt_tokens=100, completion_tokens=50, latency_s=2.0)
FAIL_STATS = CallStats(calls=1, prompt_tokens=100, completion_tokens=0, latency_s=1.0)


# Field paths as src/validator.py reports them for each rule.
RULE_FIELDS = {
    "grand_total": ["subtotal", "discount_amount", "service_charge", "tax_amount", "total_amount"],
    "subtotal_sum": ["subtotal", "line_items"],
    "date_format": ["invoice_date"],
}


def viol(*rules: str) -> list[RuleViolation]:
    return [RuleViolation(rule=r, fields=RULE_FIELDS[r], message=r) for r in rules]


def step(i: int, before: int, after: int | None, accepted: bool) -> CorrectionStep:
    return CorrectionStep(
        iteration=i, violations_before=before, violations_after=after, accepted=accepted
    )


def response(data: InvoiceData, violations=(), log=()) -> ExtractionResponse:
    violations, log = list(violations), list(log)
    extra = len(log)
    return ExtractionResponse(
        data=data,
        is_valid=not violations,
        confidence_score=max(0.0, 1 - 0.25 * len(violations)),
        iterations_used=len(log),
        validation_errors=violations,
        correction_log=log,
        stats=SP_STATS
        + CallStats(
            calls=extra,
            prompt_tokens=200 * extra,
            completion_tokens=50 * extra,
            latency_s=3.0 * extra,
        ),
    )


def right(rid: str) -> InvoiceData:
    return GT[rid].label.model_copy(deep=True)


def wrong_total(rid: str) -> InvoiceData:
    return right(rid).model_copy(update={"total_amount": 999})


def wrong_subtotal(rid: str) -> InvoiceData:
    return right(rid).model_copy(update={"subtotal": 1})


def wrong_item(rid: str) -> InvoiceData:
    d = right(rid)
    d.line_items[1].amount = 7000
    return d


FAIL = "fail"
# (run_id, id) -> (single_pass outcome, self_correct outcome)
SCENARIO = {
    (0, "vn_001"): (
        lambda: response(wrong_total("vn_001"), viol("grand_total")),
        lambda: response(right("vn_001"), log=[step(1, 1, 0, True)]),
    ),
    (0, "vn_002"): (
        lambda: response(right("vn_002"), viol("grand_total")),
        lambda: response(wrong_subtotal("vn_002"), log=[step(1, 1, 0, True)]),
    ),
    (0, "cord_001"): (FAIL, FAIL),
    (0, "cord_002"): (lambda: response(right("cord_002")), lambda: response(right("cord_002"))),
    (0, "cord_003"): (
        lambda: response(wrong_item("cord_003"), viol("subtotal_sum")),
        lambda: response(right("cord_003"), log=[step(1, 1, 0, True)]),
    ),
    (1, "vn_001"): (
        lambda: response(wrong_total("vn_001"), viol("grand_total")),
        lambda: response(wrong_total("vn_001"), viol("grand_total"), [step(1, 1, 1, False)]),
    ),
    (1, "vn_002"): (
        lambda: response(right("vn_002"), viol("date_format")),
        lambda: response(right("vn_002"), viol("date_format"), [step(1, 1, None, False)]),
    ),
    (1, "cord_001"): (lambda: response(right("cord_001")), lambda: response(right("cord_001"))),
    (1, "cord_002"): (lambda: response(right("cord_002")), lambda: response(right("cord_002"))),
    (1, "cord_003"): (
        lambda: response(wrong_item("cord_003"), viol("subtotal_sum", "grand_total")),
        lambda: response(right("cord_003"), log=[step(1, 2, 1, True), step(2, 1, 0, True)]),
    ),
}


def fake_modes(calls: list | None = None) -> dict:
    def make(arm: int):
        def fn(images: list[bytes], run_id: int) -> ExtractionResponse:
            rid = images[0].decode()
            if calls is not None:
                calls.append((run_id, rid, arm))
            outcome = SCENARIO[(run_id, rid)][arm]
            if outcome == FAIL:
                raise ExtractionError(
                    "Could not parse model output\nRaw output: {oops", stats=FAIL_STATS
                )
            return outcome()

        return fn

    return {"single_pass": make(0), "self_correct": make(1)}


def fake_load(gt: GroundTruthRecord) -> list[bytes]:
    return [gt.id.encode()]


@pytest.fixture(scope="module")
def results() -> list[RecordResult]:
    return run_benchmark(RECORDS, fake_modes(), runs=2, load=fake_load, log=None)


@pytest.fixture(scope="module")
def summary(results) -> dict:
    return summarize(results, {"model": "fake-model", "prompt_version": "v1", "runs": 2})


def counts(stat: dict) -> tuple[int, int]:
    return stat["numerator"], stat["denominator"]


# ---------------------------------------------------------------- running


def test_runs_sequentially_in_run_record_mode_order():
    calls = []
    run_benchmark(RECORDS[:2], fake_modes(calls), runs=2, load=fake_load, log=None)
    assert calls == [
        (0, "vn_001", 0),
        (0, "vn_001", 1),
        (0, "vn_002", 0),
        (0, "vn_002", 1),
        (1, "vn_001", 0),
        (1, "vn_001", 1),
        (1, "vn_002", 0),
        (1, "vn_002", 1),
    ]


def test_images_loaded_once_per_record():
    loads = []
    run_benchmark(
        RECORDS,
        fake_modes(),
        runs=2,
        load=lambda gt: loads.append(gt.id) or fake_load(gt),
        log=None,
    )
    assert loads == [r.id for r in RECORDS]


def test_extraction_error_becomes_scored_failure(results):
    failed = [r for r in results if r.response is None]
    assert {(r.run_id, r.id, r.mode) for r in failed} == {
        (0, "cord_001", "single_pass"),
        (0, "cord_001", "self_correct"),
    }
    r = failed[0]
    assert "Could not parse" in r.error
    assert r.stats == FAIL_STATS
    assert len(r.scores) == 8 and not any(r.scores.values())  # 7 field keys + count, all wrong


def test_progress_lines(capsys):
    run_benchmark(RECORDS, fake_modes(), runs=2, load=fake_load)
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 10
    assert lines[0].startswith("[run 1/2  1/5] vn_001 sp 1 viol | sc 1 rev accepted → 0 viol | ")
    assert lines[2].startswith("[run 1/2  3/5] cord_001 sp FAILED | sc FAILED | ")
    assert "vn_002 sp 1 viol | sc 1 rev failed → 1 viol" in lines[6]
    assert "cord_003 sp 2 viol | sc 2 rev accepted, accepted → 0 viol" in lines[9]
    assert lines[9].endswith("s")


def test_non_extraction_errors_propagate():
    def boom(images, run_id):
        raise ConnectionError("ollama down")

    with pytest.raises(ConnectionError):
        run_benchmark(RECORDS[:1], {"single_pass": boom}, runs=1, load=fake_load, log=None)


# ---------------------------------------------------------------- summary numbers


def test_groups_split_by_subset_and_tier(summary):
    groups = summary["groups"]
    assert list(groups) == ["all", "vn", "cord", "cord/easy", "cord/hard"]
    assert [groups[g]["n_records"] for g in groups] == [5, 2, 3, 2, 1]
    assert all(g["n_runs"] == 2 for g in groups.values())


def test_empty_groups_are_skipped():
    only_cord = [r for r in RECORDS if r.subset == "cord"]
    res = run_benchmark(only_cord, fake_modes(), runs=1, load=fake_load, log=None)
    assert list(summarize(res)["groups"]) == ["all", "cord", "cord/easy", "cord/hard"]


def test_field_accuracy_pooled_and_across_runs(summary):
    sp = summary["groups"]["all"]["modes"]["single_pass"]["field_accuracy"]
    sc = summary["groups"]["all"]["modes"]["self_correct"]["field_accuracy"]
    assert sp["per_run"] == [[44, 53], [51, 53]]
    assert counts(sp) == (95, 106)
    assert sp["mean"] == pytest.approx((44 / 53 + 51 / 53) / 2)
    assert sp["std"] == pytest.approx(abs(44 / 53 - 51 / 53) / math.sqrt(2))
    assert sp["n_runs"] == 2
    assert sc["per_run"] == [[45, 53], [52, 53]]
    assert counts(sc) == (97, 106)


def test_correction_and_regression(summary):
    paired = summary["groups"]["all"]["paired"]
    assert paired["n_pairs"] == 10  # the failed record is still paired (all wrong in both arms)
    assert paired["correction"]["per_run"] == [[2, 9], [1, 2]]
    assert counts(paired["correction"]) == (3, 11)
    assert paired["correction"]["mean"] == pytest.approx((2 / 9 + 1 / 2) / 2)
    assert paired["regression"]["per_run"] == [[1, 44], [0, 51]]
    assert counts(paired["regression"]) == (1, 95)
    assert paired["regression"]["std"] == pytest.approx((1 / 44) / math.sqrt(2))

    per_field = paired["per_field"]
    assert counts(per_field["total_amount"]["correction"]) == (1, 3)  # vn_001 ×2 + cord_001 run 0
    assert counts(per_field["subtotal"]["regression"]) == (1, 4)
    assert counts(per_field["line_items.amount"]["correction"]) == (2, 4)


def test_correction_excluding_failed_baselines(summary):
    paired = summary["groups"]["all"]["paired"]
    assert paired["n_failed_baselines"] == 1
    excl = paired["excl_failed_baselines"]
    assert excl["correction"]["per_run"] == [[2, 2], [1, 2]]  # cord_001's 7 keys gone from run 0
    assert counts(excl["regression"]) == (1, 95)  # the failed record had no right keys anyway


def test_flagged_and_unflagged_split(summary):
    paired = summary["groups"]["all"]["paired"]
    flagged, unflagged = paired["flagged"], paired["unflagged"]
    # run 0: vn_001 total fixed; cord_003 item amount fixed (line_items flagged by subtotal_sum)
    # run 1: vn_001 not fixed; cord_003 fixed
    assert flagged["correction"]["per_run"] == [[2, 2], [1, 2]]
    # vn_002's subtotal was flagged by grand_total, so its regression is on a flagged field
    assert flagged["regression"]["per_run"] == [[1, 12], [0, 11]]
    assert unflagged["regression"]["per_run"] == [[0, 32], [0, 40]]
    assert counts(unflagged["correction"]) == (0, 7)  # only the failed record's keys
    # flagged + unflagged partition every paired key
    total = paired["correction"]["denominator"] + paired["regression"]["denominator"]
    split = sum(
        x[k]["denominator"] for x in (flagged, unflagged) for k in ("correction", "regression")
    )
    assert split == total


def test_per_subset_and_tier_numbers(summary):
    g = summary["groups"]
    vn_sp, vn_sc = g["vn"]["modes"]["single_pass"], g["vn"]["modes"]["self_correct"]
    assert counts(vn_sp["critical_field_accuracy"]) == (10, 12)
    assert counts(vn_sc["critical_field_accuracy"]) == (11, 12)
    assert counts(g["vn"]["paired"]["correction"]) == (1, 2)
    assert counts(g["vn"]["paired"]["regression"]) == (1, 62)

    easy_sp = g["cord/easy"]["modes"]["single_pass"]
    assert counts(easy_sp["field_accuracy"]) == (21, 28)
    assert counts(easy_sp["extraction_failures"]) == (1, 4)
    assert counts(g["cord/hard"]["paired"]["correction"]) == (2, 2)
    assert counts(g["cord/hard"]["paired"]["regression"]) == (0, 12)
    # cord has only total_amount among the critical fields
    assert counts(g["cord"]["modes"]["single_pass"]["critical_field_accuracy"]) == (5, 6)


def test_invalid_rates_and_failures(summary):
    sp = summary["groups"]["all"]["modes"]["single_pass"]
    sc = summary["groups"]["all"]["modes"]["self_correct"]
    assert sp["invalid_rate"]["per_run"] == [[4, 5], [3, 5]]
    assert sp["invalid_rate"]["std"] == pytest.approx(0.2 / math.sqrt(2))
    # a failure is invalid (any rule) but neither math- nor format-invalid
    assert counts(sp["math_invalid_rate"]) == (5, 10)
    assert counts(sp["format_invalid_rate"]) == (1, 10)  # vn_002 run 1
    assert counts(sc["math_invalid_rate"]) == (1, 10)
    assert counts(sc["invalid_rate"]) == (3, 10)
    assert counts(sp["extraction_failures"]) == (1, 10)
    assert counts(sp["line_item_count_accuracy"]) == (9, 10)
    assert [f["id"] for f in summary["failures"]] == ["cord_001", "cord_001"]


def test_loop_behaviour(summary):
    loop = summary["groups"]["all"]["modes"]["self_correct"]["loop"]
    assert counts(loop["revision_triggered"]) == (6, 10)
    assert loop["steps"] == {"total": 7, "accepted": 5, "rejected": 1, "failed": 1}
    assert loop["mean_iterations"] == pytest.approx(7 / 9)
    assert counts(loop["ended_valid"]) == (7, 10)
    assert loop["revised_ended_valid"]["per_run"] == [[3, 3], [1, 3]]
    sp_loop = summary["groups"]["all"]["modes"]["single_pass"]["loop"]
    assert sp_loop["steps"]["total"] == 0


def test_cost(summary):
    sp = summary["groups"]["all"]["modes"]["single_pass"]["cost"]
    sc = summary["groups"]["all"]["modes"]["self_correct"]["cost"]
    assert sp["n"] == 10 and sp["mean_calls"] == pytest.approx(1.0)
    assert sc["mean_calls"] == pytest.approx(1.7)  # 8 calls in run 0, 9 in run 1
    assert sp["mean_latency_s"] == pytest.approx((9 * 2.0 + 1.0) / 10)


def test_single_run_has_no_std():
    res = run_benchmark(RECORDS, fake_modes(), runs=1, load=fake_load, log=None)
    acc = summarize(res)["groups"]["all"]["modes"]["single_pass"]["field_accuracy"]
    assert acc["std"] is None and acc["n_runs"] == 1


def test_interrupted_run_pairs_only_complete_records(results):
    partial = results[:-1]  # last record's self_correct arm missing
    paired = summarize(partial)["groups"]["all"]["paired"]
    assert paired["n_pairs"] == 9
    assert paired["correction"]["per_run"] == [[2, 9], [0, 1]]


# ---------------------------------------------------------------- files and markdown


def secret_config() -> LLMConfig:
    return LLMConfig(
        base_url="https://user:hunter2@generativelanguage.googleapis.com/v1beta/openai/?key=AIzaSECRET",
        api_key="AIzaSECRET-api-key",
        model="gemini-3.8-flash",
        reasoning_effort="low",
    )


def test_config_never_contains_the_key(tmp_path):
    config = make_config(
        secret_config(),
        records=RECORDS,
        runs=2,
        max_revisions=2,
        modes=["single_pass", "self_correct"],
    )
    out = tmp_path / "run"
    execute(out, config, RECORDS, fake_modes(), 2, fake_load, log=None)
    text = (out / "config.json").read_text()
    assert "SECRET" not in text and "hunter2" not in text
    saved = json.loads(text)
    assert saved["base_url_host"] == "generativelanguage.googleapis.com"
    assert saved["record_ids"] == [r.id for r in RECORDS]
    assert saved["status"] == "complete" and saved["finished_at"]
    assert len(saved["ground_truth_sha256"]) == 64
    for name in ("records.jsonl", "summary.json", "summary.md"):
        assert "SECRET" not in (out / name).read_text()


def test_base_url_host_keeps_port():
    assert common.base_url_host("http://localhost:11434/v1") == "localhost:11434"


def test_report_round_trip(tmp_path):
    out = tmp_path / "run"
    config = make_config(
        secret_config(),
        records=RECORDS,
        runs=2,
        max_revisions=2,
        modes=["single_pass", "self_correct"],
    )
    execute(out, config, RECORDS, fake_modes(), 2, fake_load, log=None)
    lines = (out / "records.jsonl").read_text().splitlines()
    assert len(lines) == 20
    first = json.loads(lines[0])
    assert {
        "run_id",
        "id",
        "subset",
        "tier",
        "mode",
        "response",
        "error",
        "scores",
        "stats",
    } <= first.keys()

    original_json = (out / "summary.json").read_text()
    original_md = (out / "summary.md").read_text()
    (out / "summary.json").unlink()
    (out / "summary.md").unlink()
    assert ev.main(["--report", str(out)]) == 0
    assert (out / "summary.json").read_text() == original_json
    assert (out / "summary.md").read_text() == original_md
    assert rebuild_report(out) == json.loads(original_json)


def test_interrupt_writes_partial_summary(tmp_path):
    modes = fake_modes()
    calls = 0

    def flaky(images, run_id):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise KeyboardInterrupt
        return modes["self_correct"](images, run_id)

    out = tmp_path / "run"
    config = {"model": "fake"}
    with pytest.raises(KeyboardInterrupt):
        execute(
            out,
            config,
            RECORDS,
            {"single_pass": modes["single_pass"], "self_correct": flaky},
            2,
            fake_load,
            log=None,
        )
    assert json.loads((out / "config.json").read_text())["status"] == "interrupted"
    assert len((out / "records.jsonl").read_text().splitlines()) == 5
    summary = json.loads((out / "summary.json").read_text())
    assert summary["groups"]["all"]["paired"]["n_pairs"] == 2


def test_markdown_headline(summary):
    md = ev.render_markdown(summary)
    assert md.startswith("# Benchmark: single_pass vs self_correct")
    assert "| Metric | single_pass | self_correct | Δ |" in md
    assert "| Field accuracy | 89.6% ± 9.3 (95/106) | 91.5% ± 9.3 (97/106) | +1.9 pp |" in md
    assert "| Correction success (wrong → right)² | — | 27.3% ± 19.6 (3/11) | — |" in md
    assert "| **Regression (right → wrong)**² | — | 1.1% ± 1.6 (1/95) | — |" in md
    assert "| Correction success, excl. failed baselines² | — | 75.0% ± 35.4 (3/4) | — |" in md
    assert "| Correction success on rule-flagged fields³ | — | 75.0% ± 35.4 (3/4) | — |" in md
    assert "| Regression on unflagged fields³ | — | 0.0% ± 0.0 (0/72) | — |" in md
    assert "| Model calls / record | 1.00 | 1.70 | +0.70 |" in md
    assert "## Vietnamese (`vn`) — 2 records × 2 runs" in md
    assert "## cord — hard tier — 1 record × 2 runs" in md
    assert "Meaningful on `vn`" in md
    assert "- run 0 · cord_001 · single_pass: Could not parse model output" in md
    assert "Revision calls: 7 — accepted 5, rejected 1" in md


# ---------------------------------------------------------------- dataset, loader and CLI


def tiny_png() -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(b"\x00\xff\xff\xff"))
        + chunk(b"IEND", b"")
    )


def test_default_loader_reads_images(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "vn_001.png").write_bytes(tiny_png())
    images = ev.image_loader(tmp_path)(GT["vn_001"])
    assert len(images) == 1 and images[0][:2] == b"\xff\xd8"  # normalized to JPEG


def test_select_records():
    assert [r.id for r in ev.select_records(RECORDS, "vn")] == ["vn_001", "vn_002"]
    assert [r.id for r in ev.select_records(RECORDS, ids=["cord_003", "vn_001"])] == [
        "vn_001",
        "cord_003",
    ]
    assert [r.id for r in ev.select_records(RECORDS, "cord", limit=2)] == ["cord_001", "cord_002"]
    with pytest.raises(ValueError, match="nope"):
        ev.select_records(RECORDS, ids=["nope"])


def test_real_ground_truth_loads():
    gt = ev.load_ground_truth()
    assert gt.records and all(r.image for r in gt.records)


def test_cli_args():
    args = ev.parse_args(
        ["--runs", "1", "--subset", "cord", "--ids", "cord_001", "cord_002", "--limit", "1"]
    )
    assert (args.runs, args.subset, args.ids, args.limit, args.max_revisions) == (
        1,
        "cord",
        ["cord_001", "cord_002"],
        1,
        2,
    )
    with pytest.raises(SystemExit):
        ev.parse_args(["--runs", "0"])


def test_record_result_round_trip(results):
    for r in results:
        assert RecordResult.from_json(json.loads(json.dumps(r.to_json()))) == r


def test_core_does_not_import_agent():
    from pathlib import Path

    source = Path(ev.__file__).read_text(encoding="utf-8")
    assert "src.agent" not in source.split("def main(", 1)[0]
