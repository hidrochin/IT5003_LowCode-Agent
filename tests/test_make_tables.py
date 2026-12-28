"""Tests for the ops-simulation and AP-assistant parts of report/make_tables.py (made-up data)."""

import json
import re

import pytest

from report import make_tables as mt
from report.tables import benchmark, common, operations
from scripts import ops_simulate as ops


def ops_row(id_, subset="synthetic", kind="clean", forms=(), status="auto_approved", wrong=(),
            **over):
    row = {
        "id": id_, "subset": subset, "kind": kind, "duplicate_of": None, "forms": list(forms),
        "error": None, "machine_s": 4.0, "first_status": status, "final_status": status,
        "flags": [], "review_changed": [], "calls": 1, "prompt_tokens": 1000,
        "completion_tokens": 200, "model_latency_s": 3.0, "keys": 10, "wrong_final": list(wrong),
        "wrong_final_critical": [k for k in wrong if k in ops.CRITICAL_FIELDS],
        "wrong_final_money": [k for k in wrong if ops._is_money(k)],
    }  # fmt: skip
    return row | over


ROWS = [
    ops_row("cord_001", "cord", "cord"),
    ops_row("syn_01", machine_s=8.0),
    ops_row("syn_17", kind="degraded",
            wrong=["invoice_number", "line_items[0].amount", "line_items[2].amount"]),
    ops_row("syn_20", kind="degraded_high_amount", forms=["manager"], status="reviewed",
            first_status="pending_approval", wrong=["vendor_name"]),
    ops_row("syn_06", kind="high_amount", forms=["review", "manager"], status="reviewed",
            first_status="needs_review", review_changed=["line_items"]),
    # rejected with wrong fields: not an escaped error
    ops_row("syn_11", kind="duplicate", forms=["review"], status="rejected",
            first_status="needs_review", duplicate_of="syn_01", flags=["duplicate"],
            wrong=["vendor_name"]),
    # failed before a record was stored
    {"id": "syn_15", "subset": "synthetic", "kind": "degraded", "duplicate_of": None, "forms": [],
     "decisions": [], "error": "HTTP 500: secret_detail"},
]


def ops_summary(rows=ROWS):
    return {"meta": {"started": "2026-12-28T10:00:00", "app": "App", "order_seed": 7,
                     "limit": None, "only": None},
            "summary": ops.summarize(rows), "rows": rows}  # fmt: skip


def turn(tools=(), tokens=3000):
    return {"tool_calls": [{"tool": t, "input": {}} for t in tools], "tokens": tokens,
            "answer": "private answer", "query": "q", "fails": []}  # fmt: skip


ASSISTANT = {
    "created": "2026-12-28T11:00:00", "cases": 5, "scored": 4, "passed": 3, "pass_rate": 0.75,
    "by_lang": {"en": "2/3", "vi": "1/1"}, "median_latency_s": 20.0,
    "facts": {"top_vendor": "private vendor"},
    "results": [
        {"id": "queue_en", "lang": "en", "passed": True, "latency_s": 10.0,
         "turns": [turn(["queue_overview"])]},
        {"id": "approve_en", "lang": "en", "passed": True, "latency_s": 40.0,
         "turns": [turn(["record_summary"]), turn(["review_record"], 5000)]},
        {"id": "scope_en", "lang": "en", "passed": False, "latency_s": 2.0,
         "turns": [turn(tokens=None)]},
        {"id": "spend_vn", "lang": "vi", "passed": True, "latency_s": 20.0,
         "turns": [turn(["spend_summary"], 1000)]},
        {"id": "dup_en", "lang": "en", "skipped": "'dup_id'"},
    ],
}  # fmt: skip


@pytest.fixture
def run(tmp_path, monkeypatch):
    """run(name=summary, ...) -> (exit code, {key: value}); tables are in tmp_path/generated."""
    monkeypatch.setattr(common, "ROOT", tmp_path)  # no data/ here: skips the CORD and vn statistics
    monkeypatch.setattr(common, "OUT", tmp_path / "generated")

    def _run(argv=None, **summaries):
        for name, summary in summaries.items():
            (tmp_path / name).mkdir()
            (tmp_path / name / "summary.json").write_text(json.dumps(summary))
        code = mt.main(list(summaries) if argv is None else argv)
        results = tmp_path / "generated" / "results.tex"
        text = results.read_text() if results.exists() else ""
        return code, dict(re.findall(r"^\\resdef\{([^}]*)\}\{(.*)\}$", text, re.MULTILINE))

    return _run


def body(tmp_path, name):
    """The table's data rows as lists of cells."""
    text = (tmp_path / "generated" / f"{name}.tex").read_text()
    lines = text.split("\\midrule\n", 1)[1].split("\\bottomrule")[0].strip().splitlines()
    return [line.removesuffix(r" \\").split(" & ") for line in lines]


def test_kind_and_default_labels():
    assert mt.kind_of(ops_summary()) == "ops"
    assert mt.kind_of(ASSISTANT) == "assistant"
    assert mt.kind_of({"meta": {}, "plan": {}}) == "planted"
    assert mt.kind_of({"meta": {}, "groups": {}}) == "A/B"
    assert mt.kind_of({}) is None
    assert mt.auto_label(ops_summary(), "ops") == "ops"
    assert mt.auto_label({"meta": {"model": "qwen3.5-9b"}}, "planted") == "qwenpl"


def test_ops_keys(run):
    code, keys = run(sim=ops_summary())
    assert code == 0
    expected = {
        "ops/invoices": "7", "ops/errors": "1", "ops/all/invoices": "6",
        "ops/all/straightthrough": r"50.0\%", "ops/all/straightthrough/rate": r"50.0\%",
        "ops/all/straightthrough/full": r"50.0\% (3/6)", "ops/cord/straightthrough/frac": "1/1",
        "ops/all/first/pending_approval": "1", "ops/all/final/reviewed": "2",
        "ops/cord/final/rejected": "0", "ops/all/approvedunreviewed": "4",
        "ops/all/escapedany/frac": "2/4", "ops/all/escapedcritical/frac": "1/4",
        "ops/synthetic/escapedmoney/frac": "1/3", "ops/all/fielderrors/frac": "4/50",
        "ops/path/auto/invoices": "3", "ops/path/auto/mean": "5.3", "ops/path/auto/median": "4.0",
        "ops/path/reviewmanager/invoices": "1", "ops/path/review/final/rejected": "1",
        "ops/reviewed/invoices": "2", "ops/reviewed/corrected/frac": "1/2",
        "ops/correctedfield/line_items": "1", "ops/correctedfield/total_amount": "0",
        "ops/duplicates/resubmitted": "1", "ops/duplicates/flagged": "1",
        "ops/duplicates/rejected": "1", "ops/duplicates/falseflags": "0",
        "ops/cost/calls": "1.00", "ops/cost/tokens": "1{,}200", "ops/cost/latency": "3.0",
        "ops/cost/machine": "4.7", "ops/meta/started": "2026-12-28",
    }  # fmt: skip
    assert {k: keys.get(k) for k in expected} == expected


def test_ops_tables(run, tmp_path):
    run(sim=ops_summary())
    assert body(tmp_path, "ops_escaped") == [
        [r"\texttt{syn\_17}", "Degraded scan", "auto",
         r"\texttt{invoice\_number}, \texttt{line\_items.amount} $\times$ 2"],
        [r"\texttt{syn\_20}", "Degraded scan, high amount", "manager", r"\texttt{vendor\_name}"],
    ]
    scenarios = {r[0]: r[1:] for r in body(tmp_path, "ops_scenarios")}
    assert scenarios["Degraded scan"] == [
        "2", "depends on the reading", "auto 1, error 1", "auto-approved 1", "3"]
    assert scenarios["Re-submitted duplicate"] == [
        "1", r"review $\rightarrow$ reject", "review 1", "rejected 1", "---"]
    assert not any("CORD" in name for name in scenarios)
    assert [r[:2] for r in body(tmp_path, "ops_paths")] == [
        ["auto", "3"], ["review", "1"], ["manager", "1"], [r"review $\rightarrow$ manager", "1"]]
    assert ["Invoices processed", "6", "1", "5"] in body(tmp_path, "ops_overview")
    everything = "".join(p.read_text() for p in (tmp_path / "generated").glob("*.tex"))
    assert "secret" not in everything


def test_escaped_never_lists_other_subsets():
    out = operations.ops_escaped([ops_row("vn_001", subset="vn", wrong=["vendor_name"])])
    assert "vn" not in out.replace("vendor", "") and "1 other record(s) omitted" in out


def test_ops_all_invoices_failed(run, tmp_path):
    code, keys = run(sim=ops_summary([ROWS[-1]]))
    assert code == 0
    assert keys["ops/errors"] == "1" and keys["ops/all/straightthrough/full"] == "n/a (0/0)"
    assert "ops/cost/calls" not in keys and keys["ops/path/auto/mean"] == "---"
    assert "None." in body(tmp_path, "ops_escaped")[0][0]


def test_ops_missing_and_null_fields_stay_undefined(run):
    row = ops_row("syn_01", kind=None) | {"forms": None, "wrong_final": None}
    code, keys = run(sim={"meta": None, "rows": [row],
                          "summary": {"invoices": 1, "all": {"escaped_any_field": None},
                                      "cord": None, "cost_per_invoice": {"calls": None}}})  # fmt: skip
    assert code == 0 and keys["ops/invoices"] == "1"
    assert not any(k.startswith(("ops/all", "ops/cord", "ops/cost", "ops/path")) for k in keys)


def test_every_scenario_kind_has_an_expected_route():
    kinds = {s["kind"] for s in json.loads(ops.SCENARIOS.read_text())["invoices"]}
    assert kinds == set(operations.OPS_SCENARIOS)


def test_assistant(run, tmp_path):
    code, keys = run(chat=ASSISTANT)
    assert code == 0
    expected = {
        "assistant/cases": "5", "assistant/scored": "4", "assistant/skipped": "1",
        "assistant/passed": "3", "assistant/passrate": r"75.0\%",
        "assistant/lang/en/frac": "2/3", "assistant/lang/vi/full": r"100.0\% (1/1)",
        "assistant/latency/median": "15.0", "assistant/latency/min": "2.0",
        "assistant/latency/max": "40.0", "assistant/turns": "5",
        # the case with an unknown token count is left out: (3000 + 8000 + 1000) / 3
        "assistant/tokens/case": "4{,}000", "assistant/tokens/turn": "3{,}000",
    }  # fmt: skip
    assert {k: keys.get(k) for k in expected} == expected
    rows = body(tmp_path, "assistant_cases")
    assert rows[1] == [r"\texttt{approve\_en}", "English",
                       r"\texttt{record\_summary}, \texttt{review\_record}", "yes", "40.0"]
    assert rows[2][2:] == ["---", r"\textbf{no}", "2.0"]
    assert rows[4][2:] == ["---", "skipped", "---"]
    everything = "".join(p.read_text() for p in (tmp_path / "generated").glob("*.tex"))
    assert "private" not in everything


def test_labels_and_sources(run, tmp_path):
    code, keys = run(["sim", "pilot=sim", "chat"], sim=ops_summary(), chat=ASSISTANT)
    assert code == 0
    assert keys["ops/invoices"] == keys["pilot/invoices"] == "7"
    assert (tmp_path / "generated" / "pilot_paths.tex").exists()
    assert [(r[0], r[1], r[3], r[-1]) for r in body(tmp_path, "sources")] == [
        (r"\texttt{ops}", "ops", "---", "2026-12-28"),
        (r"\texttt{pilot}", "ops", "---", "2026-12-28"),
        (r"\texttt{assistant}", "assistant", "---", "2026-12-28")]


@pytest.mark.parametrize("argv", [["missing"], ["sim", "sim"], ["Bad=sim"], ["odd"]])
def test_bad_input_keeps_the_previous_output(run, tmp_path, argv):
    run(sim=ops_summary(), odd={"x": 1}, argv=["sim"])
    before = (tmp_path / "generated" / "results.tex").read_text()
    assert run(argv)[0] == 1
    assert (tmp_path / "generated" / "results.tex").read_text() == before


def test_default_dirs(monkeypatch):
    monkeypatch.setattr(mt, "DEFAULT_OPS_DIR", None)
    monkeypatch.setattr(mt, "DEFAULT_ASSISTANT_DIR", None)
    assert mt.default_args() == list(mt.DEFAULT_DIRS)
    monkeypatch.setattr(mt, "DEFAULT_OPS_DIR", "results/x_ops")
    assert mt.default_args() == [*mt.DEFAULT_DIRS, "results/x_ops"]


def test_model_comparison_puts_models_side_by_side_per_subset():
    defs = {
        "qwen/cord/sp/fieldacc": r"94.0\%", "gemma/cord/sp/fieldacc": r"90.0\%",
        "qwen/vn/sp/fieldacc": r"65.6\%", "gemma/vn/sp/fieldacc": r"60.0\%",
        "qwenpl/subset/cord/repaired/frac": "90/90", "gemmapl/subset/cord/repaired/frac": "80/88",
    }  # fmt: skip
    out = benchmark.model_comparison([("qwen", "qwen3.5-9b-24k"), ("gemma", "gemma4-12b-32k")], defs)
    assert (r"\hdr{Measure} & \hdr{CORD qwen3.5} & \hdr{CORD gemma4} & \hdr{Vietn. qwen3.5}"
            r" & \hdr{Vietn. gemma4}") in out  # fmt: skip
    assert r"Field accuracy, single pass & 94.0\% & 90.0\% & 65.6\% & 60.0\% \\" in out
    assert r"Planted value restored & 90/90 & 80/88 & --- & --- \\" in out  # no vn planted run
