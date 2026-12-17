"""Tests for the planted-error experiment (eval/planted.py): planting, judging, summary, files.

The loop itself is the real src.agent.correct_record, driven by scripted fake clients.
"""

import json
import random
from pathlib import Path

import pytest

from eval import planted as pl
from eval.planted import (
    SKIP_MISSING,
    SKIP_NO_VIOLATION,
    SKIP_NON_INTEGER,
    TARGETS,
    Plant,
    differing_paths,
    execute,
    judge,
    mutate,
    plan_record,
    plan_target,
    rebuild_report,
    run_planted,
    summarize,
)
from src.agent import correct_record, single_pass
from src.llm import ExtractionError
from src.schema import CallStats, GroundTruthRecord, InvoiceData, LineItem
from src.validator import validate

IMAGES = [b"fake-jpeg-bytes"]
STATS = CallStats(calls=1, prompt_tokens=100, completion_tokens=50, latency_s=2.0)


def make_invoice(**overrides) -> InvoiceData:
    """A clean, rule-consistent record (same as tests/test_agent.py)."""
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


SOURCE = make_invoice()


def gt_record(rid: str = "cord_001", label: InvoiceData = SOURCE) -> GroundTruthRecord:
    return GroundTruthRecord(
        id=rid,
        image=f"images/{rid}.png",
        subset="cord",
        tier="easy",
        labeled_fields=["subtotal", "tax_amount", "total_amount", "line_items"],
        label=label,
    )


class FakeClient:
    """Returns (or raises) scripted results in order and records every call."""

    def __init__(self, *results):
        self.results = list(results)
        self.calls = []

    def extract(self, prompt, images, schema, run_id=0):
        self.calls.append((prompt, run_id))
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result, STATS


def plant(target: str, path: str, original: float, planted: float) -> Plant:
    rules = tuple(dict.fromkeys(v.rule for v in validate(_set(SOURCE, path, planted))))
    return Plant(target, "drop_digit", path, original, planted, rules)


def _set(data, path, value):
    return pl.set_path(data, path, value)


# ---------------------------------------------------------------- mutations


def test_mutations():
    assert mutate(25000, "drop_digit") == [2000, 2500, 5000]
    assert mutate(25000, "times_ten") == [250000]
    assert mutate(25000, "transpose") == [20500, 52000]
    assert mutate(1, "plus_one") == [2]
    assert mutate(1050, "drop_digit") == [100, 105, 150]  # "050" (leading zero) excluded
    assert mutate(1000, "transpose") == []  # "0100" has a leading zero; other swaps are no-ops
    assert mutate(7, "drop_digit") == []
    with pytest.raises(ValueError):
        mutate(5, "nope")


def test_path_helpers():
    assert pl.get_path(SOURCE, "line_items[1].unit_price") == 20000
    assert pl.get_path(SOURCE, "line_items[5].amount") is None
    changed = _set(SOURCE, "line_items[0].amount", 1)
    assert changed.line_items[0].amount == 1 and SOURCE.line_items[0].amount == 80000
    assert differing_paths(SOURCE, changed) == ["line_items[0].amount"]
    assert differing_paths(SOURCE, SOURCE.model_copy(update={"subtotal": 100000.0})) == []
    assert differing_paths(SOURCE, make_invoice(line_items=[])) == ["line_items"]


# ---------------------------------------------------------------- planting


def test_planting_is_deterministic():
    a = plan_record("cord_007", SOURCE, seed=0)
    b = plan_record("cord_007", SOURCE, seed=0)
    assert a == b
    # the seed matters: some other seed gives a different plan
    assert any(plan_record("cord_007", SOURCE, seed=s) != a for s in range(1, 20))


@pytest.mark.parametrize("target", TARGETS)
def test_every_target_plants_a_violation(target):
    for seed in range(10):
        p = plan_target(SOURCE, target, random.Random(seed))
        assert isinstance(p, Plant)
        assert p.target == target
        assert pl.get_path(SOURCE, p.path) == p.original != p.planted
        planted = p.apply(SOURCE)
        violations = validate(planted)
        assert violations and tuple(dict.fromkeys(v.rule for v in violations)) == p.rules
        assert differing_paths(SOURCE, planted) == [p.path]  # one error per trial
        assert validate(SOURCE) == []  # source untouched


def test_mutation_kinds():
    seen = {
        plan_target(SOURCE, t, random.Random(s)).mutation
        for t in TARGETS
        for s in range(30)
    }
    assert seen == {"drop_digit", "times_ten", "transpose", "plus_one"}
    quantity = {plan_target(SOURCE, "item_quantity", random.Random(s)).mutation for s in range(30)}
    assert quantity <= {"plus_one", "times_ten"}


def test_skip_reasons():
    no_prices = make_invoice(
        line_items=[
            LineItem(description="a", quantity=2, amount=80000),
            LineItem(description="b", quantity=1, amount=20000),
        ]
    )
    rng = random.Random(0)
    assert plan_target(no_prices, "item_unit_price", rng) == SKIP_MISSING
    # quantity present but nothing checks it without a unit price
    assert plan_target(no_prices, "item_quantity", rng) == SKIP_NO_VIOLATION
    assert plan_target(make_invoice(tax_amount=None, total_amount=100000), "tax_amount", rng) == (
        SKIP_MISSING
    )
    assert plan_target(make_invoice(tax_amount=0, total_amount=100000), "tax_amount", rng) == (
        SKIP_MISSING
    )
    # no subtotal: grand_total is skipped, so a wrong total breaks nothing
    assert plan_target(make_invoice(subtotal=None), "total_amount", rng) == SKIP_NO_VIOLATION
    halves = make_invoice(
        line_items=[LineItem(description="a", quantity=1, unit_price=0.5, amount=0.5)],
        subtotal=0.5,
        tax_amount=None,
        total_amount=0.5,
    )
    assert plan_target(halves, "item_amount", rng) == SKIP_NON_INTEGER


def test_plan_record_chooses_up_to_per_record_in_target_order():
    no_prices = make_invoice(
        line_items=[LineItem(description="a", quantity=1, amount=100000)], tax_amount=None,
        total_amount=100000,
    )
    plans, chosen = plan_record("x", no_prices, per_record=3)
    applicable = [t for t in TARGETS if isinstance(plans[t], Plant)]
    assert applicable == ["item_amount", "subtotal", "total_amount"]
    assert chosen == applicable
    for k in (1, 2):
        _, chosen = plan_record("x", SOURCE, per_record=k)
        assert len(chosen) == k and chosen == [t for t in TARGETS if t in chosen]
    _, everything = plan_record("x", SOURCE, per_record=99)
    assert everything == list(TARGETS)


# ---------------------------------------------------------------- judging (real loop, fake model)


def run_trial(p: Plant, *revisions) -> tuple[dict, FakeClient]:
    client = FakeClient(*revisions)
    response = correct_record(p.apply(SOURCE), IMAGES, client, run_id=2)
    return judge(SOURCE, p, response, gt_record()), client


def test_repaired():
    p = plant("total_amount", "total_amount", 110000, 11000)
    res, client = run_trial(p, SOURCE.model_copy(deep=True))
    assert res["outcome"] == "repaired"
    assert res["cleared"] and res["repaired"] and res["collateral_paths"] == []
    assert res["final_value"] == 110000
    assert len(client.calls) == 1 and client.calls[0][1] == 2  # run_id passed through
    assert "11000" in client.calls[0][0]  # the revision prompt shows the planted value
    assert all(res["scores_final"].values()) and not res["scores_planted"]["total_amount"]


def test_consistent_but_wrong_and_collateral():
    # tax 10000 -> 1000; the model leaves tax and "fixes" the total to match it instead.
    p = plant("tax_amount", "tax_amount", 10000, 1000)
    revised = p.apply(SOURCE).model_copy(update={"total_amount": 101000})
    res, _ = run_trial(p, revised)
    assert res["outcome"] == "consistent_but_wrong"
    assert res["cleared"] and not res["repaired"]
    assert res["collateral_paths"] == ["total_amount"]
    assert res["final_value"] == 1000
    assert not res["scores_final"]["total_amount"] and res["scores_source"]["total_amount"]


def test_repaired_with_collateral():
    # subtotal restored, but item 0 re-read as 1 × 80000 (still consistent): collateral.
    p = plant("subtotal", "subtotal", 100000, 10000)
    revised = SOURCE.model_copy(deep=True)
    revised.line_items[0].quantity, revised.line_items[0].unit_price = 1, 80000
    res, _ = run_trial(p, revised)
    assert res["outcome"] == "repaired_with_collateral"
    assert res["collateral_paths"] == ["line_items[0].quantity", "line_items[0].unit_price"]


def test_unresolved_rejected_and_failed():
    p = plant("item_amount", "line_items[0].amount", 80000, 8000)
    res, client = run_trial(p, p.apply(SOURCE))  # same answer: rejected, loop stops
    assert res["outcome"] == "unresolved" and not res["cleared"] and not res["repaired"]
    assert len(client.calls) == 1
    res, _ = run_trial(p, ExtractionError("bad json", stats=STATS))
    assert res["outcome"] == "unresolved" and res["collateral_paths"] == []


def test_item_count_change_is_not_repaired():
    p = plant("item_amount", "line_items[1].amount", 20000, 2000)
    revised = make_invoice(
        line_items=[
            LineItem(description="Cơm tấm", quantity=2, unit_price=40000, amount=80000),
            LineItem(description="Trà đá", quantity=1, unit_price=20000, amount=20000),
            LineItem(description="Extra", quantity=1, unit_price=0, amount=0),
        ]
    )
    res, _ = run_trial(p, revised)
    assert res["cleared"] and not res["repaired"]
    assert res["outcome"] == "consistent_but_wrong" and res["collateral_paths"] == ["line_items"]


# ---------------------------------------------------------------- running and summary


class Oracle:
    """Fake client for whole runs: first pass from a table, revisions by a policy."""

    def __init__(self, sources: dict[bytes, InvoiceData | Exception], policy):
        self.sources, self.policy = sources, policy
        self.prompts = []

    def extract(self, prompt, images, schema, run_id=0):
        self.prompts.append(prompt)
        source = self.sources[images[0]]
        if isinstance(source, Exception):
            raise source
        if not prompt.startswith("You previously extracted"):
            return source.model_copy(deep=True), STATS
        return self.policy(source, prompt), STATS


def fns_for(client):
    def first_pass(images, run_id):
        return single_pass(images, client, run_id), True

    def correct(data, images, run_id):
        return correct_record(data, images, client, run_id)

    return lambda gt: (first_pass, correct)


def records_and_sources():
    recs = [gt_record("cord_001"), gt_record("cord_002"), gt_record("cord_003")]
    sources = {
        b"cord_001": SOURCE,
        b"cord_002": make_invoice(total_amount=1),  # not clean
        b"cord_003": ExtractionError("bad json", stats=STATS),
    }
    return recs, sources


def load(gt):
    return [gt.id.encode()]


def repair_policy(source, prompt):
    return source.model_copy(deep=True)


def test_run_planted_rows():
    recs, sources = records_and_sources()
    client = Oracle(sources, repair_policy)
    plans, trials = run_planted(recs, fns_for(client), load, per_record=3, log=None)
    assert [p["status"] for p in plans] == ["ok", "first_pass_invalid", "first_pass_failed"]
    assert plans[1]["source_rules"] == ["grand_total"] and "plans" not in plans[1]
    assert len(trials) == 3 and all(t["id"] == "cord_001" for t in trials)
    assert [t["plant"]["target"] for t in trials] == plans[0]["chosen"]
    assert all(t["outcome"] == "repaired" for t in trials)
    assert all(t["response"]["stats"]["calls"] == 1 for t in trials)  # revision calls only
    # rerun: identical rows (deterministic planting, deterministic fake)
    again = run_planted(recs, fns_for(Oracle(sources, repair_policy)), load, log=None)
    assert again == (plans, trials)


def test_progress_log(capsys):
    recs, sources = records_and_sources()
    run_planted(recs, fns_for(Oracle(sources, repair_policy)), load)
    lines = capsys.readouterr().err.splitlines()
    assert lines[0].startswith("[1/3] cord_001 first pass cached | ")
    assert "→ repaired" in lines[0]
    assert "first_pass_invalid" in lines[1] and "first_pass_failed" in lines[2]


def mixed_policy(source, prompt):
    """Repair subtotal plants; make the arithmetic work by moving the total otherwise."""
    record = json.loads(prompt.split("image:\n\n", 1)[1].split("\n\nAutomatic", 1)[0])
    planted = InvoiceData.model_validate(record)
    if planted.subtotal != source.subtotal:
        return source.model_copy(deep=True)
    return planted  # unchanged: rejected


def test_summary_numbers_and_markdown():
    recs, sources = records_and_sources()
    plans, trials = run_planted(
        recs, fns_for(Oracle(sources, mixed_policy)), load, per_record=99, log=None
    )
    s = summarize(plans, trials, {"model": "fake", "seed": 0, "per_record": 99})
    assert s["plan"]["status"] == {"ok": 1, "first_pass_invalid": 1, "first_pass_failed": 1}
    assert s["plan"]["first_pass_cached"]["numerator"] == 2  # the failed one has no flag
    assert s["plan"]["targets"]["item_amount"] == {
        "applicable": 1,
        "chosen": 1,
        "skipped": {SKIP_MISSING: 0, SKIP_NON_INTEGER: 0, SKIP_NO_VIOLATION: 0},
    }
    o = s["overall"]
    assert o["n"] == 6
    assert o["outcomes"]["repaired"]["numerator"] == 1
    assert o["outcomes"]["unresolved"]["numerator"] == 5
    assert o["repaired"]["rate"] == pytest.approx(1 / 6)
    assert o["consistent_but_wrong"]["numerator"] == 0
    assert o["steps"] == {"total": 6, "accepted": 1, "rejected": 5, "failed": 0}
    assert o["cost"]["mean_calls"] == 1.0
    assert s["by_target"]["subtotal"]["repaired"]["numerator"] == 1
    assert s["by_target"]["total_amount"]["outcomes"]["unresolved"]["numerator"] == 1
    assert len(s["not_repaired"]) == 5
    # labels equal the source: before-plant all right, unresolved trials stay planted
    assert o["gt"]["accuracy_source"]["rate"] == 1.0
    assert o["gt"]["regression"]["numerator"] == 5  # every planted field is labeled here
    assert o["gt"]["accuracy_planted"]["rate"] < o["gt"]["accuracy_final"]["rate"] < 1.0
    md = pl.render_markdown(s)
    assert md.startswith("# Planted-error experiment")
    assert "| **All trials** | 6 | 16.7% (1/6) | 16.7% (1/6) |" in md
    assert "**Consistent-but-wrong**" in md
    assert "Records without a clean first pass (no trials): cord_002 (first_pass_invalid: " in md


def test_execute_and_report_round_trip(tmp_path):
    recs, sources = records_and_sources()
    out = tmp_path / "run"
    config = {"model": "fake", "seed": 0, "per_record": 2, "run_id": 0}
    execute(out, config, recs, fns_for(Oracle(sources, repair_policy)), load, log=None)
    saved = json.loads((out / "config.json").read_text())
    assert saved["status"] == "complete" and saved["finished_at"]
    assert len((out / "plans.jsonl").read_text().splitlines()) == 3
    assert len((out / "trials.jsonl").read_text().splitlines()) == 2
    original_json = (out / "summary.json").read_text()
    original_md = (out / "summary.md").read_text()
    (out / "summary.json").unlink()
    (out / "summary.md").unlink()
    assert pl.main(["--report", str(out)]) == 0
    assert (out / "summary.json").read_text() == original_json
    assert (out / "summary.md").read_text() == original_md
    assert rebuild_report(out) == json.loads(original_json)


def test_interrupt_writes_partial_summary(tmp_path):
    recs, sources = records_and_sources()
    calls = 0

    def flaky(source, prompt):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt
        return source.model_copy(deep=True)

    out = tmp_path / "run"
    config = {"seed": 0, "per_record": 3, "run_id": 0}
    with pytest.raises(KeyboardInterrupt):
        execute(out, config, recs, fns_for(Oracle(sources, flaky)), load, log=None)
    assert json.loads((out / "config.json").read_text())["status"] == "interrupted"
    assert json.loads((out / "summary.json").read_text())["overall"]["n"] == 1


def test_cli_args():
    args = pl.parse_args(["--subset", "cord", "--ids", "cord_001", "--limit", "1", "--seed", "4"])
    assert (args.subset, args.ids, args.limit, args.seed) == ("cord", ["cord_001"], 1, 4)
    assert (args.per_record, args.run_id, args.max_revisions) == (3, 0, 2)
    for bad in (["--per-record", "0"], ["--limit", "0"], ["--max-revisions", "0"]):
        with pytest.raises(SystemExit):
            pl.parse_args(bad)


def test_core_does_not_import_agent():
    source = Path(pl.__file__).read_text(encoding="utf-8")
    assert "from src.agent" not in source.split("def main(", 1)[0]
    assert "from src.agent import" in source  # main() wires the real loop
