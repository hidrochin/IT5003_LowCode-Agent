"""Accounts-payable operations simulation: a batch of invoices through the published Dify workflow.

Usage:
    uv run python scripts/ops_simulate.py plan                 # the batch, in processing order
    uv run python scripts/ops_simulate.py run [--reset] [--limit N] [--only ID ...]
    uv run python scripts/ops_simulate.py reset                # delete its records and Dify runs

run
    Uploads each invoice to the "Invoice Extraction Agent" workflow over Dify's Service API
    (streaming), exactly as a client would, and answers the Human Input forms as a simulated
    reviewer and manager (scripted decisions below). The extraction, rules, business checks,
    routing and records are all real; only the people are simulated. Per invoice it records the
    route, the final status, the fields the reviewer changed (from the record's review_log), the
    processing time and the model cost, and scores the final record against the ground truth.
    Output: results/<timestamp>_ops/summary.json + summary.md (results/ is gitignored). The
    records stay in the records DB for the dashboard and the AP Assistant.

The batch: the 30 CORD receipts (data/ground_truth.json, public) + 20 synthetic VN invoices
(eval/ops_scenarios.json, drawn by dify/samples/make_ops_samples.py), shuffled with a fixed seed,
with every re-submitted duplicate after its original. Vietnamese invoices from data/local/ are
never used.

Simulated people:
- reviewer: changes every labeled field the extraction got wrong to the ground truth (CORD labels
  amounts and line items only; synthetic invoices label everything), then approves, or rejects
  when the scenario says so (re-submitted duplicates, printed arithmetic errors, a future date);
  on CORD it always approves;
- manager: approves, unless the record carries a duplicate flag.
Each person answers instantly, so the times are machine time only.

Environment: DIFY_API (http://localhost/v1), DIFY_WORKFLOW_KEY (the app's Service API key; if
unset, a temporary key is created in Dify's database and deleted afterwards), RECORDS_API
(http://localhost:8000), RECORDS_DB (data/records/records.db), DIFY_APP_NAME.
"""

import argparse
import json
import os
import random
import secrets
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from datetime import datetime
from pathlib import Path
from statistics import mean, median
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.metrics import score_record  # noqa: E402
from eval.normalize import field_match  # noqa: E402
from src.schema import (  # noqa: E402
    CRITICAL_FIELDS,
    LINE_ITEM_FIELDS,
    SCALAR_FIELDS,
    GroundTruthRecord,
    InvoiceData,
)

SCENARIOS = ROOT / "eval" / "ops_scenarios.json"
CORD_GT = ROOT / "data" / "ground_truth.json"
ORDER_SEED = 7
USER = "ops-sim"
DB_CONTAINER = "docker-db_postgres-1"
MONEY_SCALARS = ("subtotal", "discount_amount", "service_charge", "tax_amount", "total_amount")
TEXT_FIELDS = ("vendor_name", "invoice_number", "invoice_date")


# ---------------------------------------------------------------- the batch


def load_batch() -> list[dict[str, Any]]:
    """CORD receipts + synthetic invoices, in processing order."""
    items = []
    for rec in json.loads(CORD_GT.read_text())["records"]:
        if rec["subset"] != "cord":
            continue
        items.append({"id": rec["id"], "subset": "cord", "image": f"data/{rec['image']}",
                      "gt": rec, "kind": "cord", "duplicate_of": None,
                      "review_decision": "approve"})
    for s in json.loads(SCENARIOS.read_text())["invoices"]:
        gt = {"id": s["id"], "image": s["image"], "subset": "synthetic", "tier": None,
              "labeled_fields": [*SCALAR_FIELDS, "line_items"], "label": s["label"]}
        items.append({"id": s["id"], "subset": "synthetic", "image": s["image"], "gt": gt,
                      "kind": s["kind"], "duplicate_of": s["duplicate_of"],
                      "review_decision": s["review_decision"]})
    return order(items, ORDER_SEED)


def order(items: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    """Shuffle with `seed`, then move each duplicate to just after a later point than its
    original (a re-submission can't arrive before the invoice it repeats)."""
    out = list(items)
    random.Random(seed).shuffle(out)
    for item in [i for i in out if i["duplicate_of"]]:
        pos = {i["id"]: n for n, i in enumerate(out)}
        if pos[item["id"]] < pos[item["duplicate_of"]]:
            out.remove(item)
            pos_orig = next(n for n, i in enumerate(out) if i["id"] == item["duplicate_of"])
            # a few invoices later, not immediately after the original
            out.insert(min(len(out), pos_orig + 4), item)
    return out


def ground_truth(item: dict[str, Any]) -> GroundTruthRecord:
    # model_construct: the synthetic subset is not one of the evaluation's subsets
    gt = item["gt"]
    return GroundTruthRecord.model_construct(
        id=gt["id"], image=gt["image"], subset=gt["subset"], tier=gt.get("tier"),
        labeled_fields=gt["labeled_fields"], label=InvoiceData.model_validate(gt["label"]),
    )


# ---------------------------------------------------------------- simulated people


def _form_number(value: float | None) -> str:
    if value is None:
        return ""
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def reviewer_inputs(
    defaults: dict[str, Any], gt: GroundTruthRecord
) -> tuple[dict[str, str], list[str]]:
    """The review form's answer: the pre-filled values, with every labeled field the extraction
    got wrong replaced by the ground truth. Returns (inputs, corrected field names)."""
    inputs = {k: "" if v is None else str(v) for k, v in defaults.items()}
    corrected = []
    label = gt.label
    for f in SCALAR_FIELDS:
        if f not in gt.labeled_fields or f not in inputs:
            continue
        shown = inputs[f].strip() or None
        want = getattr(label, f)
        if field_match(f, shown, want):
            continue
        inputs[f] = (want or "") if f in TEXT_FIELDS else _form_number(want)
        corrected.append(f)
    if "line_items" in gt.labeled_fields and "line_items" in inputs:
        try:
            shown_items = json.loads(inputs["line_items"] or "[]")
        except json.JSONDecodeError:
            shown_items = []
        want_items = [it.model_dump() for it in label.line_items]
        wrong = len(shown_items) != len(want_items) or any(
            want[f] is not None and not field_match(f, (shown or {}).get(f), want[f])
            for shown, want in zip(shown_items, want_items)
            for f in LINE_ITEM_FIELDS
        )
        if wrong:
            fixed = []
            for i, want in enumerate(want_items):
                base = shown_items[i] if i < len(shown_items) else {}
                # keep the extracted value where the label has none (CORD prints no unit price)
                fixed.append({f: want[f] if want[f] is not None else base.get(f)
                              for f in LINE_ITEM_FIELDS})
            inputs["line_items"] = json.dumps(fixed, ensure_ascii=False)
            corrected.append("line_items")
    return inputs, corrected


def reviewer_action(item: dict[str, Any]) -> str:
    return "reject" if item["review_decision"] == "reject" else "approve"


def manager_action(flags: list[dict[str, Any]]) -> str:
    return "reject" if any(f.get("code") == "duplicate" for f in flags) else "approve"


# ---------------------------------------------------------------- Dify


def _sse(response: httpx.Response):
    for line in response.iter_lines():
        if line.startswith("data:"):
            text = line[5:].strip()
            if text:
                try:
                    yield json.loads(text)
                except json.JSONDecodeError:
                    continue


class Workflow:
    """The published workflow over Dify's Service API: upload, run, answer forms."""

    def __init__(self, base: str, key: str):
        self.http = httpx.Client(base_url=base, headers={"Authorization": f"Bearer {key}"},
                                 timeout=httpx.Timeout(600, connect=10))

    def upload(self, path: Path) -> str:
        with path.open("rb") as fh:
            r = self.http.post("/files/upload", data={"user": USER},
                               files={"file": (path.name, fh, "image/jpeg")})
        r.raise_for_status()
        return r.json()["id"]

    def _follow(self, stream_ctx, seen: set[str]) -> dict[str, Any]:
        """Read events until the run pauses at a new form or finishes."""
        out: dict[str, Any] = {"form": None, "finished": None, "run_id": None, "error": None}
        with stream_ctx as r:
            if r.status_code >= 400:
                r.read()
                out["error"] = f"HTTP {r.status_code}: {r.text[:300]}"
                return out
            for ev in _sse(r):
                kind = ev.get("event")
                out["run_id"] = ev.get("workflow_run_id") or out["run_id"]
                if kind == "human_input_required":
                    token = ev["data"]["form_token"]
                    if token not in seen:
                        seen.add(token)
                        out["form"] = ev["data"]
                elif kind == "workflow_finished":
                    out["finished"] = ev["data"]
                    break
                elif kind == "workflow_paused" and out["form"]:
                    break
                elif kind == "error":
                    out["error"] = ev.get("message") or json.dumps(ev)[:300]
                    break
        return out

    def run(self, file_id: str, seen: set[str]) -> dict[str, Any]:
        body = {"inputs": {"invoice": {"type": "image", "transfer_method": "local_file",
                                       "upload_file_id": file_id}},
                "response_mode": "streaming", "user": USER}
        return self._follow(self.http.stream("POST", "/workflows/run", json=body), seen)

    def answer(self, token: str, action: str, inputs: dict[str, str]) -> None:
        r = self.http.post(f"/form/human_input/{token}",
                           json={"action": action, "inputs": inputs, "user": USER})
        r.raise_for_status()

    def resume(self, run_id: str, seen: set[str]) -> dict[str, Any]:
        return self._follow(
            self.http.stream("GET", f"/workflow/{run_id}/events", params={"user": USER}), seen)


def _psql(sql: str) -> str:
    out = subprocess.run(
        ["docker", "exec", DB_CONTAINER, "psql", "-U", "postgres", "-d", "dify", "-At", "-c", sql],
        capture_output=True, text=True, check=True)
    return out.stdout.strip()


def create_temp_key(app_name: str) -> tuple[str, str]:
    """A temporary Service API key for the app, inserted the way Dify stores its keys."""
    row = _psql(f"select id, tenant_id from apps where name = '{app_name}' "
                "order by created_at desc limit 1;")
    if not row:
        raise SystemExit(f"No Dify app named {app_name!r}")
    app_id, tenant_id = row.split("|")
    token = "app-" + secrets.token_urlsafe(18)
    key_id = _psql(f"insert into api_tokens (app_id, tenant_id, type, token) values "
                   f"('{app_id}', '{tenant_id}', 'app', '{token}') returning id;").splitlines()[0]
    return key_id, token


def delete_temp_key(key_id: str) -> None:
    _psql(f"delete from api_tokens where id = '{key_id}';")


def reset_dify() -> int:
    """Delete the simulation's runs from Dify (Logs page): every run started by the end user
    USER, with its node executions, forms, pauses and uploaded files. Returns the run count.

    Dify's tables have no foreign keys between these rows, so the order below is the only
    guard; it is one transaction."""
    users = f"select id from end_users where session_id = '{USER}'"
    runs = f"select id from workflow_runs where created_by in ({users})"
    forms = f"select id from hitlv2_forms where workflow_run_id in ({runs})"
    pauses = f"select id from workflow_pauses where workflow_run_id in ({runs})"
    nodes = f"select id from workflow_node_executions where workflow_run_id in ({runs})"
    n_runs = int(_psql(f"select count(*) from workflow_runs where created_by in ({users});"))
    keys = [k for k in _psql(f"select key from upload_files where created_by in ({users});")
            .splitlines() if k]
    _psql(
        "begin;"
        f"delete from hitlv2_audit_events where form_id in ({forms});"
        f"delete from hitlv2_delivery_attempts where form_id in ({forms});"
        f"delete from hitlv2_deliveries where form_id in ({forms});"
        f"delete from hitlv2_recipients where form_id in ({forms});"
        f"delete from hitlv2_forms where workflow_run_id in ({runs});"
        f"delete from workflow_pause_reasons where pause_id in ({pauses});"
        f"delete from workflow_pauses where workflow_run_id in ({runs});"
        f"delete from workflow_node_execution_offload where node_execution_id in ({nodes});"
        f"delete from workflow_node_executions where workflow_run_id in ({runs});"
        f"delete from workflow_app_logs where workflow_run_id in ({runs});"
        f"delete from workflow_runs where created_by in ({users});"
        f"delete from upload_files where created_by in ({users});"
        "commit;"
    )
    storage = Path(os.getenv("DIFY_DOCKER_DIR", "~/Desktop/dify/docker")).expanduser() \
        / "volumes" / "app" / "storage"
    for key in keys:
        (storage / key).unlink(missing_ok=True)
    return n_runs


# ---------------------------------------------------------------- records


def records_api() -> httpx.Client:
    return httpx.Client(base_url=os.getenv("RECORDS_API", "http://localhost:8000"), timeout=30)


def records_db() -> Path:
    p = Path(os.getenv("RECORDS_DB", "data/records/records.db"))
    return p if p.is_absolute() else ROOT / p


def sim_sources(batch: list[dict[str, Any]]) -> set[str]:
    return {Path(i["image"]).name for i in batch}


def sim_run_ids() -> set[str]:
    """Dify runs started by the simulation's end user."""
    out = _psql("select r.id from workflow_runs r join end_users u on r.created_by = u.id "
                f"where u.session_id = '{USER}';")
    return {line for line in out.splitlines() if line}


def reset(batch: list[dict[str, Any]]) -> int:
    """Delete the records a simulation stored: an uploaded file name of the batch, and a note
    from one of its Dify runs ("Dify run <id>") or from its simulated people. Other records
    (e.g. someone's manual test with the same file) are kept. Call before reset_dify()."""
    names = sim_sources(batch)
    runs = sim_run_ids()
    with closing(sqlite3.connect(records_db())) as db, db:
        ids = [rid for rid, source, note in db.execute("SELECT id, source, note FROM records")
               if source in names and (note or "").startswith(("Dify run ", "simulated "))
               and ((note or "").startswith("simulated ") or note[len("Dify run "):] in runs)]
        db.executemany("DELETE FROM records WHERE id = ?", [(i,) for i in ids])
        n = len(ids)
        if db.execute("SELECT count(*) FROM records").fetchone()[0] == 0:
            db.execute("DELETE FROM sqlite_sequence WHERE name = 'records'")
    return n


# ---------------------------------------------------------------- one invoice


def process(wf: Workflow, item: dict[str, Any], api: httpx.Client) -> dict[str, Any]:
    gt = ground_truth(item)
    row: dict[str, Any] = {"id": item["id"], "subset": item["subset"], "kind": item["kind"],
                           "duplicate_of": item["duplicate_of"], "forms": [], "decisions": [],
                           "reviewer_corrected": [], "error": None}
    seen: set[str] = set()
    t0 = time.monotonic()
    machine = 0.0
    file_id = wf.upload(ROOT / item["image"])
    step = wf.run(file_id, seen)
    machine += time.monotonic() - t0
    for _ in range(4):  # at most review + manager, with slack
        if step["error"] or step["finished"] or not step["form"]:
            break
        form = step["form"]
        # find the record before a PATCH replaces its note (which holds the run id)
        rec_id = row.get("record_id") or _record_by_note(api, step["run_id"])
        row["record_id"] = rec_id
        names = {i.get("output_variable_name") for i in form.get("inputs", [])}
        defaults = form.get("resolved_default_values") or {}
        if "vendor_name" in names:
            who = "review"
            inputs, corrected = reviewer_inputs(
                {n: defaults.get(n) for n in names if n}, gt)
            action = reviewer_action(item)
            inputs["note"] = f"simulated reviewer: {action}"
            if action == "approve":
                row["reviewer_corrected"] = corrected
            else:
                inputs = {n: "" if defaults.get(n) is None else str(defaults.get(n))
                          for n in names if n}
                inputs["note"] = "simulated reviewer: reject"
        else:
            who = "manager"
            flags = api.get(f"/records/{rec_id}").json().get("business_flags") or [] \
                if rec_id is not None else []
            action = manager_action(flags)
            inputs = {n: "" for n in names if n}
            inputs["note"] = f"simulated manager: {action}"
        row["forms"].append(who)
        row["decisions"].append(f"{who}:{action}")
        wf.answer(form["form_token"], action, inputs)
        t1 = time.monotonic()
        step = wf.resume(step["run_id"], seen)
        machine += time.monotonic() - t1
    row["machine_s"] = round(machine, 2)
    row["run_id"] = step["run_id"]
    if step["error"]:
        row["error"] = step["error"]
    outputs = (step["finished"] or {}).get("outputs") or {}
    if step["finished"] and step["finished"].get("status") not in (None, "succeeded"):
        row["error"] = row["error"] or f"run {step['finished'].get('status')}: " \
                                       f"{step['finished'].get('error')}"
    record_id = outputs.get("record_id") or row.get("record_id") \
        or _record_by_note(api, step["run_id"])
    row["record_id"] = record_id
    if record_id is None:
        row["error"] = row["error"] or "no record stored"
        return row
    stored = api.get(f"/records/{record_id}").json()
    row.update(_from_stored(stored, gt))
    return row


def _record_by_note(api: httpx.Client, run_id: str | None) -> int | None:
    """The record a run stored: the workflow's Save record step writes the run id in the note."""
    if not run_id:
        return None
    for rec in reversed(api.get("/records").json()):
        if run_id in (rec.get("note") or ""):
            return rec["id"]
    return None


def _from_stored(stored: dict[str, Any], gt: GroundTruthRecord) -> dict[str, Any]:
    """Route, final status, reviewer changes, cost and correctness of a stored record."""
    log = stored.get("review_log") or []
    first_status = log[0]["from_status"] if log else stored["status"]
    changed = sorted({f for e in log if e.get("actor") == "reviewer"
                      for f in (e.get("changed") or {})})
    stats = ((stored.get("extraction") or {}).get("stats")) or {}
    final = InvoiceData.model_validate(stored["record"])
    extracted = InvoiceData.model_validate(
        (stored.get("extraction") or {}).get("data") or stored["record"])
    scores_final = score_record(final, gt)
    scores_extracted = score_record(extracted, gt)
    wrong_final = sorted(k for k, ok in scores_final.items() if not ok)
    wrong_extracted = sorted(k for k, ok in scores_extracted.items() if not ok)
    return {
        "first_status": first_status,
        "final_status": stored["status"],
        "flags": [f["code"] for f in stored.get("business_flags") or []],
        "violations": [v["rule"] for v in stored.get("violations") or []],
        "extraction_violations": [v["rule"] for v in
                                  (stored.get("extraction") or {}).get("validation_errors") or []],
        "revisions": (stored.get("extraction") or {}).get("iterations_used"),
        "review_changed": changed,
        "calls": stats.get("calls"),
        "prompt_tokens": stats.get("prompt_tokens"),
        "completion_tokens": stats.get("completion_tokens"),
        "model_latency_s": stats.get("latency_s"),
        "keys": len(scores_final),
        "wrong_extracted": wrong_extracted,
        "wrong_final": wrong_final,
        "wrong_final_critical": [k for k in wrong_final if k in CRITICAL_FIELDS],
        "wrong_final_money": [k for k in wrong_final if _is_money(k)],
    }


def _is_money(key: str) -> bool:
    return key in MONEY_SCALARS or key.endswith((".amount", ".unit_price"))


# ---------------------------------------------------------------- summary


def path_of(row: dict[str, Any]) -> str:
    return " → ".join(["auto"] if not row["forms"] else row["forms"])


def _ratio(n: int, d: int) -> dict[str, Any]:
    return {"n": n, "d": d, "rate": round(n / d, 4) if d else None}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in rows if not r.get("error") and "final_status" in r]
    approved = [r for r in ok if r["final_status"] in ("auto_approved", "reviewed")]
    auto = [r for r in ok if r["final_status"] == "auto_approved"]
    unreviewed = [r for r in approved if "review" not in r["forms"]]
    dup_items = [r for r in ok if r["duplicate_of"]]
    paths: dict[str, list[dict[str, Any]]] = {}
    for r in ok:
        paths.setdefault(path_of(r), []).append(r)
    corrections: dict[str, int] = {}
    for r in ok:
        for f in r["review_changed"]:
            corrections[f] = corrections.get(f, 0) + 1

    def subset_block(sub: list[dict[str, Any]]) -> dict[str, Any]:
        sub_approved = [r for r in sub if r["final_status"] in ("auto_approved", "reviewed")]
        sub_unrev = [r for r in sub_approved if "review" not in r["forms"]]
        return {
            "invoices": len(sub),
            "straight_through": _ratio(sum(r["final_status"] == "auto_approved" for r in sub),
                                       len(sub)),
            "first_status": _count(r["first_status"] for r in sub),
            "final_status": _count(r["final_status"] for r in sub),
            "approved_without_review": len(sub_unrev),
            "escaped_any_field": _ratio(sum(bool(r["wrong_final"]) for r in sub_unrev),
                                        len(sub_unrev)),
            "escaped_critical": _ratio(sum(bool(r["wrong_final_critical"]) for r in sub_unrev),
                                       len(sub_unrev)),
            "escaped_money": _ratio(sum(bool(r["wrong_final_money"]) for r in sub_unrev),
                                    len(sub_unrev)),
            "field_errors_in_approved": _ratio(
                sum(len(r["wrong_final"]) for r in sub_approved),
                sum(r["keys"] for r in sub_approved)),
        }

    return {
        "invoices": len(rows),
        "errors": [{"id": r["id"], "error": r["error"]} for r in rows if r.get("error")],
        "all": subset_block(ok),
        "cord": subset_block([r for r in ok if r["subset"] == "cord"]),
        "synthetic": subset_block([r for r in ok if r["subset"] == "synthetic"]),
        "paths": {p: {"invoices": len(rs),
                      "final_status": _count(r["final_status"] for r in rs),
                      "mean_machine_s": round(mean(r["machine_s"] for r in rs), 1),
                      "median_machine_s": round(median(r["machine_s"] for r in rs), 1)}
                  for p, rs in sorted(paths.items())},
        "reviewer_corrections_by_field": dict(sorted(corrections.items(),
                                                     key=lambda kv: -kv[1])),
        "reviewed_invoices": sum("review" in r["forms"] for r in ok),
        "reviewed_with_corrections": sum(bool(r["review_changed"]) for r in ok),
        "duplicates": {
            "resubmitted": len(dup_items),
            "flagged": sum("duplicate" in r["flags"] for r in dup_items),
            "rejected": sum(r["final_status"] == "rejected" for r in dup_items),
            "false_flags": sum("duplicate" in r["flags"] for r in ok if not r["duplicate_of"]),
        },
        "unreviewed_approved": len(unreviewed),
        "auto_approved": len(auto),
        "cost_per_invoice": {
            "calls": _mean(r["calls"] for r in ok),
            "tokens": _mean((r["prompt_tokens"] or 0) + (r["completion_tokens"] or 0)
                            for r in ok if r["calls"] is not None),
            "model_latency_s": _mean(r["model_latency_s"] for r in ok),
            "machine_s": _mean(r["machine_s"] for r in ok),
        },
    }


def _count(values) -> dict[str, int]:
    out: dict[str, int] = {}
    for v in values:
        out[v] = out.get(v, 0) + 1
    return dict(sorted(out.items()))


def _mean(values) -> float | None:
    vals = [v for v in values if v is not None]
    return round(mean(vals), 2) if vals else None


def _pct(r: dict[str, Any]) -> str:
    return "—" if r["rate"] is None else f"{100 * r['rate']:.1f}% ({r['n']}/{r['d']})"


def markdown(summary: dict[str, Any], rows: list[dict[str, Any]], meta: dict[str, Any]) -> str:
    s = summary
    lines = [
        "# AP operations simulation",
        "",
        f"- **Date:** {meta['started']} → {meta['finished']} · **Workflow:** "
        f"{meta['app']} (Dify, published) · **Batch:** {s['invoices']} invoices "
        f"({s['cord']['invoices']} CORD + {s['synthetic']['invoices']} synthetic), order seed "
        f"{ORDER_SEED}",
        "- Real: extraction + self-correction, rules, business checks, routing, Human Input "
        "forms, records. Simulated: the reviewer (corrects labeled fields to the ground truth, "
        "approves or rejects per scenario) and the manager (approves unless duplicate). Times "
        "are machine time (people answer instantly).",
        "- **Escaped** = approved without a human review (auto-approved, or manager-only) but a "
        "labeled field is wrong against the ground truth. Consistent ≠ correct: the rules pass, "
        "the record is still wrong.",
        "",
        "| | All | CORD | Synthetic |",
        "|---|--:|--:|--:|",
    ]
    for key, name in [("straight_through", "Straight-through (auto-approved)"),
                      ("escaped_any_field", "Escaped: any labeled field wrong"),
                      ("escaped_critical", "Escaped: critical field wrong"),
                      ("escaped_money", "Escaped: an amount wrong"),
                      ("field_errors_in_approved", "Wrong fields in approved records")]:
        lines.append(f"| {name} | {_pct(s['all'][key])} | {_pct(s['cord'][key])} | "
                     f"{_pct(s['synthetic'][key])} |")
    lines += ["", "## Routing", "", "| Path | Invoices | Final status | Mean / median machine "
              "time (s) |", "|---|--:|---|--:|"]
    for p, v in s["paths"].items():
        fs = ", ".join(f"{k} {n}" for k, n in v["final_status"].items())
        lines.append(f"| {p} | {v['invoices']} | {fs} | {v['mean_machine_s']} / "
                     f"{v['median_machine_s']} |")
    d = s["duplicates"]
    lines += [
        "",
        f"First status: {s['all']['first_status']} · final: {s['all']['final_status']}",
        "",
        f"Duplicates: {d['resubmitted']} re-submitted, {d['flagged']} flagged, {d['rejected']} "
        f"rejected; {d['false_flags']} duplicate flags on non-duplicates.",
        "",
        "## Human work",
        "",
        f"- Invoices reviewed: {s['reviewed_invoices']}; with field corrections: "
        f"{s['reviewed_with_corrections']}",
        "- Fields corrected by the reviewer: "
        + (", ".join(f"`{k}` {v}" for k, v in s["reviewer_corrections_by_field"].items())
           or "none"),
        "",
        "## Cost per invoice",
        "",
        f"- Model calls {s['cost_per_invoice']['calls']}, tokens "
        f"{s['cost_per_invoice']['tokens']}, model latency "
        f"{s['cost_per_invoice']['model_latency_s']} s (recorded at extraction; a cache hit "
        f"repeats the recorded numbers), machine time {s['cost_per_invoice']['machine_s']} s.",
        "",
        "## Per invoice",
        "",
        "| # | Invoice | Kind | Path | Decisions | First → final | Flags | Wrong after "
        "(extracted) | Time (s) |",
        "|--:|---|---|---|---|---|---|---|--:|",
    ]
    for n, r in enumerate(rows, 1):
        if r.get("error"):
            lines.append(f"| {n} | {r['id']} | {r['kind']} | — | — | ERROR | — | "
                         f"{r['error'][:80]} | {r.get('machine_s', '—')} |")
            continue
        lines.append(
            f"| {n} | {r['id']} | {r['kind']} | {path_of(r)} | {', '.join(r['decisions']) or '—'}"
            f" | {r['first_status']} → {r['final_status']} | {', '.join(r['flags']) or '—'} | "
            f"{len(r['wrong_final'])} ({len(r['wrong_extracted'])}) | {r['machine_s']} |")
    if s["errors"]:
        lines += ["", "## Errors", ""] + [f"- {e['id']}: {e['error']}" for e in s["errors"]]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- commands


def cmd_plan(args) -> int:
    for n, item in enumerate(load_batch(), 1):
        extra = f" (duplicate of {item['duplicate_of']})" if item["duplicate_of"] else ""
        print(f"{n:3d}  {item['id']:<9} {item['kind']}{extra}")
    return 0


def cmd_reset(args) -> int:
    print(f"deleted {reset(load_batch())} simulation record(s) from {records_db()}")
    print(f"deleted {reset_dify()} simulation run(s) from Dify")
    return 0


def cmd_run(args) -> int:
    batch = load_batch()
    if args.only:
        batch = [i for i in batch if i["id"] in args.only]
    if args.limit:
        batch = batch[: args.limit]
    if args.reset:
        print(f"reset: deleted {reset(load_batch())} earlier simulation record(s) and "
              f"{reset_dify()} Dify run(s)")
    app = os.getenv("DIFY_APP_NAME", "Invoice Extraction Agent")
    key = os.getenv("DIFY_WORKFLOW_KEY")
    key_id = None
    if not key:
        key_id, key = create_temp_key(app)
    started = datetime.now().isoformat(timespec="seconds")
    rows = []
    try:
        wf = Workflow(os.getenv("DIFY_API", "http://localhost/v1"), key)
        api = records_api()
        for n, item in enumerate(batch, 1):
            row = None
            for attempt in range(3):  # the workflow may be republished mid-run
                try:
                    row = process(wf, item, api)
                    if not row.get("error") or attempt == 2:
                        break
                except (httpx.HTTPError, KeyError) as e:
                    row = {"id": item["id"], "subset": item["subset"], "kind": item["kind"],
                           "duplicate_of": item["duplicate_of"], "forms": [], "decisions": [],
                           "error": f"{type(e).__name__}: {e}"}
                print(f"  retry {item['id']} after: {row.get('error')}")
                time.sleep(5)
            rows.append(row)
            status = row.get("error") or (f"{path_of(row):<17} {row['first_status']} → "
                                          f"{row['final_status']}  flags={row['flags']}  "
                                          f"wrong={len(row['wrong_final'])}")
            print(f"[{n:2d}/{len(batch)}] {item['id']:<9} {row.get('machine_s', 0):6.1f}s  "
                  f"{status}")
    finally:
        if key_id:
            delete_temp_key(key_id)
    meta = {"started": started, "finished": datetime.now().isoformat(timespec="seconds"),
            "app": app, "order_seed": ORDER_SEED, "limit": args.limit, "only": args.only}
    summary = summarize(rows)
    out_dir = ROOT / "results" / f"{datetime.now():%Y%m%d-%H%M%S}_ops"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(
        {"meta": meta, "summary": summary, "rows": rows}, indent=2, ensure_ascii=False))
    (out_dir / "summary.md").write_text(markdown(summary, rows, meta))
    a = summary["all"]
    print(f"\nstraight-through {_pct(a['straight_through'])}, escaped (any field) "
          f"{_pct(a['escaped_any_field'])}, errors {len(summary['errors'])} -> "
          f"{out_dir.relative_to(ROOT)}/summary.md")
    return 0 if not summary["errors"] else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan", help="print the batch in processing order").set_defaults(fn=cmd_plan)
    sub.add_parser("reset", help="delete the simulation's records").set_defaults(fn=cmd_reset)
    p = sub.add_parser("run", help="process the batch through Dify")
    p.add_argument("--reset", action="store_true", help="delete earlier simulation records first")
    p.add_argument("--limit", type=int, help="only the first N invoices of the order")
    p.add_argument("--only", nargs="+", help="invoice ids to run")
    p.set_defaults(fn=cmd_run)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
