"""The Dify workflow DSL (dify/invoice_workflow.yml): graph wiring and the Code nodes' logic.

Dify itself is not needed: the graph is checked structurally, and each Code node's `main` is run
here with the JSON shapes the invoice API returns. The end-to-end run through Dify is described
in docs/dify_workflow.md.
"""

import importlib.util
import json
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

DIFY = Path(__file__).resolve().parents[1] / "dify"
DSL = DIFY / "invoice_workflow.yml"
API = "http://invoice-agent:8000"


@pytest.fixture(scope="module")
def graph() -> dict:
    return yaml.safe_load(DSL.read_text())["workflow"]["graph"]


@pytest.fixture(scope="module")
def nodes(graph) -> dict[str, dict]:
    return {n["id"]: n["data"] for n in graph["nodes"]}


def _main(nodes: dict, node_id: str):
    scope: dict = {}
    exec(nodes[node_id]["code"], scope)
    return scope["main"]


def _handles(graph, node_id: str) -> set[str]:
    return {e["sourceHandle"] for e in graph["edges"] if e["source"] == node_id}


def _targets(graph, node_id: str, handle: str) -> set[str]:
    return {e["target"] for e in graph["edges"]
            if e["source"] == node_id and e["sourceHandle"] == handle}


# ---------------------------------------------------------------- wiring


def test_yaml_is_the_generators_output():
    spec = importlib.util.spec_from_file_location("build_workflow", DIFY / "build_workflow.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.render() == DSL.read_text(), "rerun: uv run python dify/build_workflow.py"


def test_edges_connect_existing_nodes_with_matching_types(graph, nodes):
    assert len(nodes) == len(graph["nodes"])  # unique ids
    for e in graph["edges"]:
        assert e["source"] in nodes and e["target"] in nodes, e["id"]
        assert e["data"]["sourceType"] == nodes[e["source"]]["type"], e["id"]
        assert e["data"]["targetType"] == nodes[e["target"]]["type"], e["id"]


def test_every_node_is_reachable_and_leads_to_end(graph, nodes):
    out: dict[str, set[str]] = {n: set() for n in nodes}
    for e in graph["edges"]:
        out[e["source"]].add(e["target"])
    seen, todo = set(), ["start"]
    while todo:
        n = todo.pop()
        if n not in seen:
            seen.add(n)
            todo.extend(out[n])
    assert seen == set(nodes)
    assert [n for n, targets in out.items() if not targets] == ["end"]


def test_every_branch_and_form_action_is_wired(graph, nodes):
    for node_id, data in nodes.items():
        if data["type"] == "if-else":
            assert _handles(graph, node_id) == {c["case_id"] for c in data["cases"]} | {"false"}
        if data["type"] == "human-input":
            actions = {a["id"] for a in data["user_actions"]}
            assert _handles(graph, node_id) == actions | {"__timeout"}
            assert _targets(graph, node_id, "__timeout") == {"get_final"}


def test_invalid_input_goes_to_the_fix_form_and_then_ends(graph):
    assert _targets(graph, "input_ok", "true") == {"review_choice"}
    assert _targets(graph, "input_ok", "false") == {"fix"}
    assert _targets(graph, "fix_ok", "true") == {"review_choice"}
    assert _targets(graph, "fix_ok", "false") == {"get_final"}


def test_every_patch_is_checked(graph):
    assert _targets(graph, "review_patch", "source") == {"review_result"}
    assert _targets(graph, "manager_patch", "source") == {"manager_result"}
    assert _targets(graph, "manager_result", "source") == {"get_final"}


def test_human_input_forms(nodes):
    forms = {i: d for i, d in nodes.items() if d["type"] == "human-input"}
    assert set(forms) == {"review", "fix", "manager"}
    for data in forms.values():
        assert data["version"] == "2"
        assert data["recipients_spec"] == [{"type": "initiator"}]
        assert (data["timeout"], data["timeout_unit"]) == (3, "day")
        slots = [s.split("#}}")[0] for s in data["form_content"].split("{{#$output.")[1:]]
        assert slots == [i["output_variable_name"] for i in data["inputs"]]

    def defaults(form):
        return {i["output_variable_name"]: i["default"]["selector"]
                for i in forms[form]["inputs"] if i["default"]["type"] == "variable"}

    assert defaults("review")["total_amount"] == ["saved", "total_amount"]
    assert defaults("review")["line_items"] == ["saved", "line_items"]
    # The fix form starts from what the reviewer typed, including the note.
    assert defaults("fix")["total_amount"] == ["review", "total_amount"]
    assert defaults("fix")["note"] == ["review", "note"]
    assert "{{#review_body.error#}}" in forms["fix"]["form_content"]


def test_review_body_prefers_the_fixed_form(nodes):
    agg = nodes["review_choice"]
    assert agg["type"] == "variable-aggregator"
    assert agg["variables"] == [["fix_body", "body"], ["review_body", "body"]]
    assert nodes["review_patch"]["body"]["data"][0]["value"] == "{{#review_choice.output#}}"
    assert nodes["fix_body"]["code"] == nodes["review_body"]["code"]


def test_http_nodes_call_the_invoice_api(nodes):
    http = {i: d for i, d in nodes.items() if d["type"] == "http-request"}
    assert all(d["url"].startswith(API) for d in http.values())
    assert http["checks"]["url"] == f"{API}/checks"
    # The record is saved without a status, so the API's routing (src/business.py) decides it.
    save_body = http["save"]["body"]["data"][0]["value"]
    assert http["save"]["url"] == f"{API}/records" and '"status"' not in save_body
    assert http["review_patch"]["method"] == http["manager_patch"]["method"] == "patch"


def test_end_reports_status_and_message(nodes):
    names = [o["variable"] for o in nodes["end"]["outputs"]]
    assert names[:4] == ["status", "record_status", "message", "record_id"]


# ---------------------------------------------------------------- Code nodes

STORED = {
    "id": 7,
    "status": "needs_review",
    "record": {
        "vendor_name": "Cửa hàng A", "invoice_number": "0001", "invoice_date": "2026-12-15",
        "line_items": [{"description": "Cà phê", "quantity": 2, "unit_price": 25000.0,
                        "amount": 50000.0}],
        "subtotal": 50000.0, "discount_amount": 0.0, "service_charge": 0.0,
        "tax_amount": None, "total_amount": 50000.0,
    },
    "violations": [{"rule": "grand_total", "message": "Total does not add up."}],
    "business_flags": [{"code": "duplicate", "severity": "review",
                        "message": "Possible duplicate of record(s) 2.", "details": {}}],
    "review_log": [],
}
CHECKS = {"flags": STORED["business_flags"], "route": "needs_review"}


def test_saved_builds_form_defaults_and_issues(nodes):
    out = _main(nodes, "saved")(json.dumps(STORED), 201, json.dumps(CHECKS), 200)
    assert (out["record_id"], out["status"]) == (7, "needs_review")
    assert out["total_amount"] == "50000" and out["tax_amount"] == ""
    assert json.loads(out["line_items"]) == STORED["record"]["line_items"]
    assert "Total does not add up." in out["issues"] and "[review] Possible duplicate" in out["issues"]
    assert json.loads(out["form_defaults"])["vendor_name"] == "Cửa hàng A"


def test_saved_raises_on_api_error(nodes):
    with pytest.raises(Exception, match="HTTP 422"):
        _main(nodes, "saved")("{}", 422, json.dumps(CHECKS), 200)


def _review(nodes, action="approve", node="review_body", **changes):
    saved = _main(nodes, "saved")(json.dumps(STORED), 201, json.dumps(CHECKS), 200)
    form = {k: saved[k] for k in ("vendor_name", "invoice_number", "invoice_date", "subtotal",
                                  "discount_amount", "service_charge", "tax_amount",
                                  "total_amount", "line_items")}
    form.update({"note": "", **changes})
    return _main(nodes, node)(action, saved["form_defaults"], **form)


def _body(out) -> dict:
    assert out["outcome"] == "ok" and out["error"] == "", out
    return json.loads(out["body"])


def test_review_sends_only_changed_fields(nodes):
    out = _review(nodes, total_amount="55.000", tax_amount="5,000", note=" checked ")
    assert _body(out) == {"action": "approve", "actor": "reviewer", "note": "checked",
                          "fields": {"total_amount": 55000, "tax_amount": 5000}}
    assert out["changed"] == ["tax_amount", "total_amount"]


@pytest.mark.parametrize("typed, expected", [
    ("1.250.000", 1250000), ("1,250,000", 1250000), ("1250000 VND", 1250000),
    ("1.250.000 đ", 1250000), ("14,184.20", 14184.2), ("12.5", 12.5),
])
def test_review_reads_vietnamese_and_english_amounts(nodes, typed, expected):
    assert _body(_review(nodes, total_amount=typed))["fields"] == {"total_amount": expected}


def test_review_same_amount_typed_differently_is_no_change(nodes):
    out = _review(nodes, total_amount="50.000 VND", invoice_date="15/12/2026")
    assert _body(out) == {"action": "approve", "actor": "reviewer", "note": None}


def test_review_reads_day_first_dates(nodes):
    assert _body(_review(nodes, invoice_date="03/01/2027"))["fields"] == {"invoice_date": "2027-01-03"}


def test_review_unchanged_form_sends_no_fields(nodes):
    out = _review(nodes)
    assert _body(out) == {"action": "approve", "actor": "reviewer", "note": None}
    assert out["changed"] == []


def test_review_clears_a_field_and_edits_line_items(nodes):
    items = [dict(STORED["record"]["line_items"][0], quantity=3, amount="75.000")]
    body = _body(_review(nodes, invoice_number=" ", line_items=json.dumps(items)))
    assert body["fields"] == {"invoice_number": None, "line_items": [
        {"description": "Cà phê", "quantity": 3, "unit_price": 25000, "amount": 75000}]}


def test_review_reject_ignores_edits(nodes):
    out = _review(nodes, action="reject", total_amount="abc", note="duplicate")
    assert _body(out) == {"action": "reject", "actor": "reviewer", "note": "duplicate"}


def test_review_reports_every_invalid_entry_without_raising(nodes):
    out = _review(nodes, total_amount="abc", invoice_date="next week", subtotal="1.25.000",
                  line_items='[{"description": "x", "amount": "lots", "colour": "red"}, 5]')
    assert out["outcome"] == "invalid" and out["body"] == "" and out["changed"] == []
    errors = out["error"].splitlines()
    assert "- Total: 'abc' is not an amount (e.g. 1250000, 1.250.000 or 1,250,000 VND)." in errors
    assert "- Invoice date: 'next week' is not a date (use YYYY-MM-DD or DD/MM/YYYY)." in errors
    assert "- Subtotal: '1.25.000' is not an amount (e.g. 1250000, 1.250.000 or 1,250,000 VND)." in errors
    assert "- Line item 1: unknown key(s) colour." in errors
    assert "- Line item 1: amount 'lots' is not a number." in errors
    assert "- Line item 2: expected an object with description, quantity, unit_price, amount." in errors


@pytest.mark.parametrize("text, message", [
    # The JSON parser's wording differs between Python versions (Dify's sandbox runs another).
    ('[{"description": "x",}]', "- Line items: not valid JSON ("),
    ('{"description": "x"}', "- Line items: expected a JSON list"),
    ('[{"description": 5}]', "- Line item 1: description must be text."),
])
def test_review_reports_broken_line_items(nodes, text, message):
    out = _review(nodes, line_items=text)
    assert out["outcome"] == "invalid" and out["error"].startswith(message)


def test_review_rejects_an_unknown_action(nodes):
    out = _review(nodes, action="maybe")
    assert out["outcome"] == "invalid" and "Unknown action 'maybe'" in out["error"]


def test_fix_form_uses_the_same_checks(nodes):
    assert _review(nodes, node="fix_body", total_amount="x")["outcome"] == "invalid"
    assert _body(_review(nodes, node="fix_body", total_amount="60.000"))["fields"] == {
        "total_amount": 60000}


APPROVE = json.dumps({"action": "approve", "actor": "reviewer"})
REJECT = json.dumps({"action": "reject", "actor": "manager"})


@pytest.mark.parametrize("node, sent, code, status, error", [
    ("review_result", APPROVE, 200, "reviewed", ""),
    ("review_result", APPROVE, 200, "pending_approval", ""),
    ("review_result", APPROVE, 200, "needs_review", "reviewer's decision (approve) left the record in status 'needs_review'"),
    ("review_result", APPROVE, 422, "", "Saving the reviewer's decision failed: HTTP 422"),
    ("manager_result", REJECT, 200, "rejected", ""),
    ("manager_result", REJECT, 200, "pending_approval", "manager's decision (reject) left the record"),
    ("manager_result", REJECT, 502, "", "Saving the manager's decision failed: HTTP 502"),
])
def test_patch_results_report_errors_instead_of_raising(nodes, node, sent, code, status, error):
    body = json.dumps({"status": status}) if code == 200 else '{"detail": "boom"}'
    out = _main(nodes, node)(body, code, sent)
    assert out["status"] == status
    assert (error in out["error"]) and (bool(out["error"]) == bool(error))


def test_approval_view(nodes):
    stored = dict(STORED, status="pending_approval", review_log=[{
        "at": "2026-12-23T00:00:00+00:00", "actor": "reviewer", "action": "approve",
        "from_status": "needs_review", "to_status": "pending_approval",
        "changed": {"total_amount": [50000, 24750000]}, "note": "ok"}])
    stored["record"] = dict(STORED["record"], total_amount=24750000.0)
    summary = _main(nodes, "approval_view")(json.dumps(stored), 200)["summary"]
    assert "- Total: 24,750,000" in summary.splitlines()
    assert "reviewer: approve (needs_review → pending_approval), changed total_amount" in summary


def _final(nodes, status="reviewed", code=200, **ran):
    """Final result as Dify calls it: variables of nodes that did not run are None."""
    stored = dict(STORED, status=status, review_log=[{
        "at": "2026-12-23T00:00:00+00:00", "actor": "reviewer", "action": "approve",
        "from_status": "needs_review", "to_status": "reviewed",
        "changed": {"total_amount": [50000, 55000]}, "note": "ok"}])
    args = dict.fromkeys(["review_action", "fix_action", "fix_outcome", "fix_error",
                          "manager_action", "review_error", "manager_error"])
    args.update(ran)
    return _main(nodes, "final")(json.dumps(stored) if code == 200 else "down", code, **args)


def test_final_after_a_completed_review(nodes):
    out = _final(nodes, review_action="approve", review_error="")
    assert (out["status"], out["record_status"], out["message"]) == ("reviewed", "reviewed", "")
    assert out["review"] == ["reviewer approve: needs_review -> reviewed (changed total_amount) - ok"]
    assert out["flags"] == ["duplicate: Possible duplicate of record(s) 2."]


def test_final_auto_approved_ran_no_form(nodes):
    out = _final(nodes, status="auto_approved")
    assert (out["status"], out["message"]) == ("auto_approved", "")


@pytest.mark.parametrize("ran, status, message", [
    ({"review_action": ""}, "needs_review", "The review form timed out"),
    ({"review_action": "approve", "fix_action": ""}, "needs_review", "The fix input form timed out"),
    ({"review_action": "approve", "review_error": "", "manager_action": ""}, "pending_approval",
     "The manager approval form timed out"),
    ({"review_action": "approve", "fix_action": "approve", "fix_outcome": "invalid",
      "fix_error": "- Total: 'x' is not an amount"}, "needs_review", "invalid entries twice"),
])
def test_final_explains_a_run_that_left_the_invoice_waiting(nodes, ran, status, message):
    out = _final(nodes, status=status, **ran)
    assert out["status"] == out["record_status"] == status
    assert message in out["message"]


def test_final_reports_a_failed_save_as_error(nodes):
    out = _final(nodes, status="pending_approval", review_action="approve", review_error="",
                 manager_action="approve", manager_error="Saving the manager's decision failed: HTTP 502")
    assert (out["status"], out["record_status"]) == ("error", "pending_approval")
    assert out["message"].startswith("Saving the manager's decision failed")


def test_final_reports_an_unreadable_record_as_error(nodes):
    out = _final(nodes, code=502)
    assert out["status"] == "error" and "HTTP 502" in out["message"]


def test_final_keeps_the_save_error_when_the_record_is_gone(nodes):
    out = _final(nodes, code=404, review_action="approve",
                 review_error="Saving the reviewer's decision failed: HTTP 404")
    assert out["status"] == "error"
    assert out["message"].splitlines() == [
        "Saving the reviewer's decision failed: HTTP 404",
        "Reading the final record failed: HTTP 404: down"]


def test_manager_body(nodes):
    out = _main(nodes, "manager_body")("reject", "  over budget ")
    assert json.loads(out["body"]) == {"action": "reject", "actor": "manager", "note": "over budget"}
