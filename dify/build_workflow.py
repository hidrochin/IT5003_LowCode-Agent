"""Generate dify/invoice_workflow.yml, the Dify DSL of the accounts-payable workflow.

    uv run python dify/build_workflow.py            # writes dify/invoice_workflow.yml

The DSL is long and repetitive (positions, edge ids, node boilerplate), so it is built here and
the YAML is the artifact that gets imported into Dify. tests/test_dify_dsl.py checks that the YAML
matches this script and runs every Code node's `main` locally.
"""

import sys
import textwrap
from pathlib import Path

import yaml

API = "http://invoice-agent:8000"
OUT = Path(__file__).with_name("invoice_workflow.yml")
SCALARS = ["vendor_name", "invoice_number", "invoice_date", "subtotal", "discount_amount",
           "service_charge", "tax_amount", "total_amount"]
LABELS = {
    "vendor_name": "Vendor", "invoice_number": "Invoice number", "invoice_date": "Invoice date",
    "subtotal": "Subtotal", "discount_amount": "Discount", "service_charge": "Service charge",
    "tax_amount": "Tax", "total_amount": "Total",
}
FORM_TIMEOUT_DAYS = 3

nodes, edges = [], []
TYPES = {}


def code(s: str) -> str:
    return textwrap.dedent(s).lstrip("\n")


def node(nid, x, y, data, height=54):
    TYPES[nid] = data["type"]
    data.setdefault("selected", False)
    data.setdefault("desc", "")
    nodes.append({
        "data": data, "height": height, "id": nid,
        "position": {"x": x, "y": y}, "positionAbsolute": {"x": x, "y": y},
        "selected": False, "sourcePosition": "right", "targetPosition": "left",
        "type": "custom", "width": 244,
    })


def edge(src, dst, handle="source"):
    edges.append({
        "data": {"isInIteration": False, "isInLoop": False,
                 "sourceType": TYPES[src], "targetType": TYPES[dst]},
        "id": f"{src}-{handle}-{dst}-target", "source": src, "sourceHandle": handle,
        "target": dst, "targetHandle": "target", "type": "custom", "zIndex": 0,
    })


def http(nid, x, y, title, desc, method, url, body=None, read=30):
    node(nid, x, y, {
        "authorization": {"config": None, "type": "no-auth"},
        "body": ({"data": [{"id": f"{nid}-body", "key": "", "type": "text", "value": body}], "type": "json"}
                 if body is not None else {"data": [], "type": "none"}),
        "desc": desc, "headers": "", "method": method, "params": "",
        "retry_config": {"max_retries": 1, "retry_enabled": False, "retry_interval": 1000},
        "ssl_verify": True, "timeout": {"connect": 10, "read": read, "write": 30},
        "title": title, "type": "http-request", "url": url, "variables": [],
    }, height=135)


def code_node(nid, x, y, title, desc, src, inputs, outputs):
    node(nid, x, y, {
        "code": code(src), "code_language": "python3", "desc": desc,
        "outputs": {k: {"children": None, "type": t} for k, t in outputs.items()},
        "title": title, "type": "code",
        "variables": [{"value_selector": sel, "value_type": vt, "variable": name}
                      for name, sel, vt in inputs],
    })


def human(nid, x, y, title, desc, form_content, inputs, actions, subject):
    node(nid, x, y, {
        "type": "human-input", "version": "2", "title": title, "desc": desc,
        "recipients_spec": [{"type": "initiator"}],
        "message_template": {
            "subject": subject,
            "body": "An invoice is waiting for your decision. Review it and submit: {{#url#}}",
        },
        "debug_mode": {"enabled": False, "channels": []},
        "form_content": form_content,
        "inputs": [{"type": "paragraph", "output_variable_name": name,
                    "default": ({"type": "variable", "selector": sel, "value": ""} if sel
                                else {"type": "constant", "selector": [], "value": ""})}
                   for name, sel in inputs],
        "user_actions": [{"id": aid, "title": t, "button_style": s} for aid, t, s in actions],
        "timeout": FORM_TIMEOUT_DAYS, "timeout_unit": "day",
    }, height=200)


def if_is(nid, x, y, title, desc, selector, value, case_id, cond_id, height=126):
    node(nid, x, y, {
        "cases": [{"case_id": case_id, "id": case_id, "logical_operator": "and", "conditions": [{
            "comparison_operator": "is", "id": cond_id, "value": value, "varType": "string",
            "variable_selector": selector}]}],
        "desc": desc, "title": title, "type": "if-else",
    }, height=height)


# ---------------------------------------------------------------- 1-3: start, extract, parse
node("start", 30, 300, {
    "desc": "Upload one invoice or receipt (JPG, PNG, WebP or PDF)", "title": "Start", "type": "start",
    "variables": [{
        "allowed_file_extensions": [], "allowed_file_types": ["image", "document"],
        "allowed_file_upload_methods": ["local_file", "remote_url"], "label": "Invoice (image or PDF)",
        "max_length": 1, "options": [], "required": True, "type": "file", "variable": "invoice",
    }],
}, height=90)

node("extract", 330, 300, {
    "authorization": {"config": None, "type": "no-auth"},
    "body": {"data": [{"file": ["start", "invoice"], "id": "key-value-file", "key": "file",
                       "type": "file", "value": ""}], "type": "form-data"},
    "desc": "Self-correcting extraction (POST /extract/upload)", "headers": "", "method": "post",
    "params": "", "retry_config": {"max_retries": 1, "retry_enabled": False, "retry_interval": 1000},
    "ssl_verify": True, "timeout": {"connect": 10, "read": 300, "write": 60},
    "title": "Extract invoice", "type": "http-request", "url": f"{API}/extract/upload", "variables": [],
}, height=135)

code_node("parse", 630, 300, "Parse result", "Read is_valid, confidence_score and the rule violations", '''
    import json


    def main(body: str, status_code: int) -> dict:
        if status_code != 200:
            raise Exception(f"Invoice API returned HTTP {status_code}: {body[:500]}")
        result = json.loads(body)
        return {
            "is_valid": bool(result["is_valid"]),
            "confidence_score": float(result["confidence_score"]),
            # Code-node arrays are limited to 30 items; the full result is saved by /records.
            "violations": [v["message"] for v in result["validation_errors"]][:30],
            "revisions": int(result["iterations_used"]),
        }
''', [("body", ["extract", "body"], "string"), ("status_code", ["extract", "status_code"], "number")],
    {"is_valid": "boolean", "confidence_score": "number", "violations": "array[string]",
     "revisions": "number"})

# ---------------------------------------------------------------- 4-6: checks, save, read saved
http("checks", 930, 300, "Business checks",
     "POST /checks: duplicate, high amount, future date, new vendor (stores nothing)",
     "post", f"{API}/checks", body='{"result": {{#extract.body#}}}')

http("save", 1230, 300, "Save record",
     "POST /records without a status: the API routes it (auto_approved / needs_review / "
     "pending_approval)",
     "post", f"{API}/records",
     body='{"note": "Dify run {{#sys.workflow_run_id#}}", "result": {{#extract.body#}}}')

code_node("saved", 1530, 300, "Read saved record",
          "Record id and status, the issues for the reviewer and the form's default values", '''
    import json

    SCALARS = ("vendor_name", "invoice_number", "invoice_date", "subtotal", "discount_amount",
               "service_charge", "tax_amount", "total_amount")


    def _text(value) -> str:
        if value is None:
            return ""
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value)


    def main(saved: str, saved_code: int, checks: str, checks_code: int) -> dict:
        if checks_code != 200:
            raise Exception(f"Checks API returned HTTP {checks_code}: {checks[:500]}")
        if saved_code not in (200, 201):
            raise Exception(f"Records API returned HTTP {saved_code}: {saved[:500]}")
        stored = json.loads(saved)
        flags = json.loads(checks)["flags"]
        record = stored["record"]

        issues = ["**Rule violations**"]
        issues += [f"- {v['message']}" for v in stored["violations"]] or ["- none"]
        issues += ["", "**Business checks**"]
        issues += [f"- [{f['severity']}] {f['message']}" for f in flags] or ["- none"]

        defaults = {f: _text(record[f]) for f in SCALARS}
        defaults["line_items"] = json.dumps(record["line_items"], ensure_ascii=False, indent=1)
        return {
            "record_id": stored["id"],
            "status": stored["status"],
            "flags": [f"{f['code']}: {f['message']}" for f in flags][:30],
            "issues": "\\n".join(issues),
            "form_defaults": json.dumps(defaults, ensure_ascii=False),
            **defaults,
        }
''', [("saved", ["save", "body"], "string"), ("saved_code", ["save", "status_code"], "number"),
      ("checks", ["checks", "body"], "string"), ("checks_code", ["checks", "status_code"], "number")],
    {"record_id": "number", "status": "string", "flags": "array[string]", "issues": "string",
     "form_defaults": "string", **{f: "string" for f in SCALARS}, "line_items": "string"})

# ---------------------------------------------------------------- 7: route on the stored status
node("route", 1830, 300, {
    "cases": [
        {"case_id": "needs_review", "id": "needs_review", "logical_operator": "and", "conditions": [{
            "comparison_operator": "is", "id": "c0a1f1e2-1111-4c3b-9d2e-000000000001",
            "value": "needs_review", "varType": "string", "variable_selector": ["saved", "status"]}]},
        {"case_id": "pending_approval", "id": "pending_approval", "logical_operator": "and", "conditions": [{
            "comparison_operator": "is", "id": "c0a1f1e2-1111-4c3b-9d2e-000000000002",
            "value": "pending_approval", "varType": "string", "variable_selector": ["saved", "status"]}]},
    ],
    "desc": "needs_review → reviewer; pending_approval → manager; else (auto_approved) → done",
    "title": "Route by status", "type": "if-else",
}, height=174)

# ---------------------------------------------------------------- reviewer: form, check, fix form
INPUT_HELP = ("Amounts may use thousand separators and a currency (1250000, 1.250.000 or "
              "1,250,000 VND); dates YYYY-MM-DD or DD/MM/YYYY; empty = not printed.")


def review_form(heading: list[str], defaults_from: str) -> tuple[str, list]:
    lines = heading + [
        "Why it needs a person:", "", "{{#saved.issues#}}", "",
        f"Correct any field that is wrong, then click **Approve**, or **Reject** the invoice. "
        f"{INPUT_HELP}", "",
    ]
    for f in SCALARS:
        lines += [f"**{LABELS[f]}**", "", "{{#$output." + f + "#}}", ""]
    lines += ["**Line items** (JSON list: description, quantity, unit_price, amount)", "",
              "{{#$output.line_items#}}", "", "**Note** (optional)", "", "{{#$output.note#}}"]
    inputs = [(f, [defaults_from, f]) for f in [*SCALARS, "line_items"]]
    inputs.append(("note", [defaults_from, "note"] if defaults_from != "saved" else None))
    return "\n".join(lines), inputs


content, inputs = review_form(["## Review invoice #{{#saved.record_id#}}", ""], "saved")
human("review", 2130, 60, "Review invoice",
      "The reviewer corrects fields and approves or rejects; the run waits here",
      content, inputs, [("approve", "Approve", "primary"), ("reject", "Reject", "default")],
      "Invoice waiting for review")

# Build review and Fix input share this code: validate the form, then build the PATCH body from
# the fields the reviewer changed. Invalid input is reported (outcome "invalid"), never raised,
# so the run can show the errors in a second form instead of failing.
BUILD_REVIEW = '''
    import json
    import math
    import re
    import unicodedata
    from datetime import date

    SCALARS = ("vendor_name", "invoice_number", "invoice_date", "subtotal", "discount_amount",
               "service_charge", "tax_amount", "total_amount")
    TEXT_FIELDS = ("vendor_name", "invoice_number")
    MONEY_FIELDS = ("subtotal", "discount_amount", "service_charge", "tax_amount", "total_amount")
    LABELS = {"invoice_date": "Invoice date", "subtotal": "Subtotal", "discount_amount": "Discount",
              "service_charge": "Service charge", "tax_amount": "Tax", "total_amount": "Total"}
    ITEM_KEYS = ("description", "quantity", "unit_price", "amount")

    # Money and dates are parsed with the rules of eval/normalize.py (normalize_money,
    # normalize_date); Dify's code sandbox cannot import our package, so they are copied here.
    _CURRENCY_RE = re.compile(r"vnđ|vnd|đồng|idr|usd|rp\\.?|đ|₫|\\$", re.IGNORECASE)
    _MONEY_BODY_RE = re.compile(r"[\\d.,]+")
    _VN_DATE_RE = re.compile(r"ng[àa]y\\s*(\\d{1,2})\\s*th[áa]ng\\s*(\\d{1,2})\\s*n[ăa]m\\s*(\\d{4})")
    _YEAR_FIRST_RE = re.compile(r"(?<!\\d)(\\d{4})[-/.](\\d{1,2})[-/.](\\d{1,2})(?!\\d)")
    _DAY_FIRST_RE = re.compile(r"(?<!\\d)(\\d{1,2})[-/.](\\d{1,2})[-/.](\\d{4}|\\d{2})(?!\\d)")


    def _separated(s):
        groups = re.split(r"[.,]", s)
        if any(g == "" for g in groups):
            return None
        if len(groups) == 1:
            return float(s)
        seps = re.findall(r"[.,]", s)
        integer_groups, decimal = groups, ""
        if "." in seps and "," in seps:
            if seps.count(seps[-1]) != 1:
                return None
            integer_groups, decimal = groups[:-1], groups[-1]
        elif len(groups[-1]) in (1, 2) or (len(groups) == 2 and groups[0] == "0"):
            integer_groups, decimal = groups[:-1], groups[-1]
        if len(integer_groups) > 1 and (
            len(integer_groups[0]) > 3 or any(len(g) != 3 for g in integer_groups[1:])
        ):
            return None
        return float("".join(integer_groups) + ("." + decimal if decimal else ""))


    def _money(v):
        """A number from a form value ("1.250.000 VND", "1,250,000", 12.5), or None."""
        if v is None or isinstance(v, bool):
            return None
        if isinstance(v, (int, float)):
            return float(v) if math.isfinite(v) else None
        s = _CURRENCY_RE.sub("", unicodedata.normalize("NFC", str(v)).strip())
        s = re.sub(r"\\s+", "", s).replace("−", "-")
        s = re.sub(r"[.,]-$", "", s)
        negative = False
        if s.startswith("(") and s.endswith(")"):
            negative, s = True, s[1:-1]
        if s and s[0] in "+-":
            negative, s = negative or s[0] == "-", s[1:]
        s = s.rstrip(".,")
        if s and s[0] in ".,":
            s = "0" + s
        if not s or not _MONEY_BODY_RE.fullmatch(s) or not any(c.isdigit() for c in s):
            return None
        number = _separated(s)
        if number is None:
            return None
        return -number if negative else number


    def _plain(number):
        return int(number) if number is not None and float(number).is_integer() else number


    def _date(text):
        """ISO YYYY-MM-DD from ISO, DD/MM/YYYY or "Ngày .. tháng .. năm ..", or None."""
        s = unicodedata.normalize("NFC", text).strip().casefold()
        if m := _VN_DATE_RE.search(s):
            d, mo, y = m.groups()
        elif m := _YEAR_FIRST_RE.search(s):
            y, mo, d = m.groups()
        elif m := _DAY_FIRST_RE.search(s):
            d, mo, y = m.groups()
            y = "20" + y if len(y) == 2 else y
        else:
            return None
        try:
            return date(int(y), int(mo), int(d)).isoformat()
        except ValueError:
            return None


    def _items(text, errors):
        """Line items from the form's JSON, numbers parsed; None (with errors) if invalid."""
        if not text.strip():
            return []
        try:
            items = json.loads(text)
        except json.JSONDecodeError as e:
            errors.append(f"Line items: not valid JSON ({e.msg}, line {e.lineno} column {e.colno}).")
            return None
        if not isinstance(items, list):
            errors.append("Line items: expected a JSON list [ {...}, ... ].")
            return None
        clean = []
        for i, item in enumerate(items, 1):
            if not isinstance(item, dict):
                errors.append(f"Line item {i}: expected an object with {', '.join(ITEM_KEYS)}.")
                continue
            unknown = sorted(set(item) - set(ITEM_KEYS))
            if unknown:
                errors.append(f"Line item {i}: unknown key(s) {', '.join(unknown)}.")
            description = item.get("description")
            if not isinstance(description, str):
                errors.append(f"Line item {i}: description must be text.")
            row = {"description": description}
            for key in ITEM_KEYS[1:]:
                value = item.get(key)
                if value is None or value == "":
                    row[key] = None
                    continue
                number = _money(value)
                if number is None:
                    errors.append(f"Line item {i}: {key} '{value}' is not a number.")
                row[key] = _plain(number)
            clean.append(row)
        return clean


    def main(action: str, original: str, vendor_name: str, invoice_number: str,
             invoice_date: str, subtotal: str, discount_amount: str, service_charge: str,
             tax_amount: str, total_amount: str, line_items: str, note: str) -> dict:
        note = (note or "").strip() or None
        if action not in ("approve", "reject"):
            return {"outcome": "invalid", "body": "", "changed": [],
                    "error": f"- Unknown action '{action}': use Approve or Reject."}
        if action == "reject":  # edits are ignored on a rejection
            body = {"action": "reject", "actor": "reviewer", "note": note}
            return {"outcome": "ok", "body": json.dumps(body, ensure_ascii=False), "changed": [],
                    "error": ""}

        before = json.loads(original)
        after = {
            "vendor_name": vendor_name, "invoice_number": invoice_number,
            "invoice_date": invoice_date, "subtotal": subtotal,
            "discount_amount": discount_amount, "service_charge": service_charge,
            "tax_amount": tax_amount, "total_amount": total_amount,
        }
        fields, errors = {}, []
        for name in SCALARS:
            new, old = (after[name] or "").strip(), before[name].strip()
            if new == old:
                continue
            if name in TEXT_FIELDS:
                fields[name] = new or None
            elif name == "invoice_date":
                iso = _date(new) if new else None
                if new and iso is None:
                    errors.append(f"{LABELS[name]}: '{new}' is not a date (use YYYY-MM-DD or "
                                  "DD/MM/YYYY).")
                elif iso != (old or None):
                    fields[name] = iso
            else:
                number = _money(new) if new else None
                if new and number is None:
                    errors.append(f"{LABELS[name]}: '{new}' is not an amount (e.g. 1250000, "
                                  "1.250.000 or 1,250,000 VND).")
                elif number != (_money(old) if old else None):
                    fields[name] = _plain(number)
        new_items = _items(line_items or "", errors)
        if new_items is not None and new_items != json.loads(before["line_items"]):
            fields["line_items"] = new_items

        if errors:
            return {"outcome": "invalid", "body": "", "changed": [],
                    "error": "\\n".join(f"- {e}" for e in errors)}
        body = {"action": "approve", "actor": "reviewer", "note": note}
        if fields:
            body["fields"] = fields
        return {"outcome": "ok", "body": json.dumps(body, ensure_ascii=False),
                "changed": sorted(fields), "error": ""}
'''
BUILD_OUTPUTS = {"outcome": "string", "body": "string", "changed": "array[string]", "error": "string"}


def build_inputs(form: str) -> list:
    return ([("action", [form, "__action_id"], "string"), ("original", ["saved", "form_defaults"], "string")]
            + [(f, [form, f], "string") for f in SCALARS]
            + [("line_items", [form, "line_items"], "string"), ("note", [form, "note"], "string")])


code_node("review_body", 2430, 60, "Build review",
          "Check the form; PATCH body with only the fields the reviewer changed",
          BUILD_REVIEW, build_inputs("review"), BUILD_OUTPUTS)

if_is("input_ok", 2730, 60, "Input valid?", "Valid → save the review; invalid → Fix input form",
      ["review_body", "outcome"], "ok", "true", "c0a1f1e2-1111-4c3b-9d2e-000000000004")

# The graph may not contain cycles, so invalid input cannot go back to the same form: a second
# form shows the errors with the reviewer's own entries. A second invalid entry ends the run with
# the record still in the review queue (status needs_review) and the errors in `message`.
content, inputs = review_form([
    "## Fix the review of invoice #{{#saved.record_id#}}", "",
    "Your review could not be saved:", "", "{{#review_body.error#}}", "",
    "Correct these entries and submit again. If this form is also invalid, the invoice stays in "
    "the review queue.", "",
], "review")
human("fix", 3030, -240, "Fix input",
      "Shown only when the review form had invalid entries; pre-filled with what the reviewer typed",
      content, inputs, [("approve", "Approve", "primary"), ("reject", "Reject", "default")],
      "Invoice review needs a correction")

code_node("fix_body", 3330, -240, "Check fixed input",
          "Same checks as Build review, on the Fix input form", BUILD_REVIEW, build_inputs("fix"),
          BUILD_OUTPUTS)

if_is("fix_ok", 3630, -240, "Fixed input valid?", "Valid → save the review; invalid → end, still in review",
      ["fix_body", "outcome"], "ok", "true", "c0a1f1e2-1111-4c3b-9d2e-000000000005")

node("review_choice", 3930, 60, {
    "desc": "PATCH body of whichever form was valid (the fix, else the first review)",
    "output_type": "string", "title": "Review body", "type": "variable-aggregator",
    "variables": [["fix_body", "body"], ["review_body", "body"]],
}, height=130)

http("review_patch", 4230, 60, "Save review", "PATCH /records/{id}: approve (with corrections) or reject",
     "patch", f"{API}/records/{{{{#saved.record_id#}}}}", body="{{#review_choice.output#}}")

# After a PATCH: report a failed call or an unexpected status as `error` instead of raising, so the
# run still ends with the record's stored status and a readable message.
def check_patch(who: str) -> str:
    return '''
    import json

    EXPECTED = {"approve": ("reviewed", "pending_approval"), "reject": ("rejected",)}


    def main(body: str, status_code: int, sent: str) -> dict:
        action = json.loads(sent).get("action") if sent else None
        if status_code != 200:
            return {"status": "", "error": f"Saving the WHO decision failed: HTTP {status_code}: "
                                           f"{(body or '')[:300]}"}
        status = json.loads(body).get("status", "")
        if status not in EXPECTED.get(action, ()):
            return {"status": status, "error": f"Saving the WHO decision ({action}) left the record "
                                               f"in status '{status}'."}
        return {"status": status, "error": ""}
'''.replace("WHO", who)


code_node("review_result", 4530, 60, "Read review result",
          "Status after the review; a failed save becomes an error message", check_patch("reviewer's"),
          [("body", ["review_patch", "body"], "string"),
           ("status_code", ["review_patch", "status_code"], "number"),
           ("sent", ["review_choice", "output"], "string")],
          {"status": "string", "error": "string"})

if_is("need_manager", 4830, 60, "Manager needed?", "An approved high-amount invoice still needs a manager",
      ["review_result", "status"], "pending_approval", "true", "c0a1f1e2-1111-4c3b-9d2e-000000000003")

# ---------------------------------------------------------------- manager
http("load_approval", 5130, 480, "Load record", "GET /records/{id}: the record as the manager sees it",
     "get", f"{API}/records/{{{{#saved.record_id#}}}}")

code_node("approval_view", 5430, 480, "Approval summary", "Key fields, flags and the review so far", '''
    import json


    def _money(value) -> str:
        if value is None:
            return "(none)"
        return f"{value:,.0f}" if float(value).is_integer() else f"{value:,.2f}"


    def main(body: str, status_code: int) -> dict:
        if status_code != 200:
            raise Exception(f"Records API returned HTTP {status_code}: {body[:500]}")
        stored = json.loads(body)
        r = stored["record"]
        lines = [
            f"- Vendor: {r['vendor_name'] or '(none)'}",
            f"- Invoice number: {r['invoice_number'] or '(none)'}",
            f"- Date: {r['invoice_date'] or '(none)'}",
            f"- Total: {_money(r['total_amount'])}",
            f"- Line items: {len(r['line_items'])}",
            "",
            "**Business checks**",
        ]
        lines += [f"- [{f['severity']}] {f['message']}" for f in stored["business_flags"]] or ["- none"]
        lines += ["", "**History**"]
        lines += [f"- {e['actor'] or '?'}: {e['action']} ({e['from_status']} → {e['to_status']})"
                  + (f", changed {', '.join(e['changed'])}" if e.get("changed") else "")
                  for e in stored["review_log"]] or ["- extracted and saved by the agent"]
        return {"summary": "\\n".join(lines)}
''', [("body", ["load_approval", "body"], "string"),
      ("status_code", ["load_approval", "status_code"], "number")],
    {"summary": "string"})

human("manager", 5730, 480, "Manager approval",
      "A manager signs off an invoice at or above the approval threshold; the run waits here",
      "\n".join([
          "## Approve invoice #{{#saved.record_id#}}",
          "",
          "The total is at or above the approval threshold, so a manager must sign off.",
          "",
          "{{#approval_view.summary#}}",
          "",
          "**Note** (optional)",
          "",
          "{{#$output.note#}}",
      ]),
      [("note", None)],
      [("approve", "Approve payment", "primary"), ("reject", "Reject", "default")],
      "Invoice waiting for your approval")

code_node("manager_body", 6030, 480, "Build decision", "PATCH body for the manager's decision", '''
    import json


    def main(action: str, note: str) -> dict:
        body = {"action": action, "actor": "manager", "note": (note or "").strip() or None}
        return {"body": json.dumps(body, ensure_ascii=False)}
''', [("action", ["manager", "__action_id"], "string"), ("note", ["manager", "note"], "string")],
    {"body": "string"})

http("manager_patch", 6330, 480, "Save decision", "PATCH /records/{id}: approve or reject",
     "patch", f"{API}/records/{{{{#saved.record_id#}}}}", body="{{#manager_body.body#}}")

code_node("manager_result", 6630, 480, "Read decision result",
          "Status after the manager's decision; a failed save becomes an error message",
          check_patch("manager's"),
          [("body", ["manager_patch", "body"], "string"),
           ("status_code", ["manager_patch", "status_code"], "number"),
           ("sent", ["manager_body", "body"], "string")],
          {"status": "string", "error": "string"})

# ---------------------------------------------------------------- final record, end
http("get_final", 6930, 300, "Get final record", "GET /records/{id}: the stored status after every path",
     "get", f"{API}/records/{{{{#saved.record_id#}}}}")

code_node("final", 7230, 300, "Final result",
          "Final status, what the people changed, and why the run stopped where it did", '''
    import json


    def _waiting(form: str, status: str) -> str:
        return (f"The {form} form timed out; the invoice is still waiting ({status}). "
                "Open it from the records queue to finish it.")


    def main(body: str, status_code: int, review_action: str, fix_action: str,
             fix_outcome: str, fix_error: str, manager_action: str, review_error: str,
             manager_error: str) -> dict:
        # Variables of nodes that did not run are None.
        if status_code != 200:
            errors = [e for e in (manager_error, review_error) if e]
            errors.append(f"Reading the final record failed: HTTP {status_code}: {(body or '')[:300]}")
            return {"status": "error", "record_status": "", "flags": [], "review": [], "record": {},
                    "message": "\\n".join(errors)}
        stored = json.loads(body)
        record_status = stored["status"]
        record = stored["record"]
        # Code-node arrays are limited to 30 items; the full record is in /records.
        record["line_items"] = record["line_items"][:30]
        review = [
            f"{e['actor'] or '?'} {e['action']}: {e['from_status']} -> {e['to_status']}"
            + (f" (changed {', '.join(e['changed'])})" if e.get("changed") else "")
            + (f" - {e['note']}" if e.get("note") else "")
            for e in stored["review_log"]
        ]

        status, message = record_status, ""
        if manager_error or review_error:
            status, message = "error", manager_error or review_error
        elif manager_action == "":
            message = _waiting("manager approval", record_status)
        elif fix_outcome == "invalid":
            message = ("The review could not be saved (invalid entries twice); the invoice stays in "
                       "the review queue:\\n" + (fix_error or ""))
        elif fix_action == "":
            message = _waiting("fix input", record_status)
        elif review_action == "":
            message = _waiting("review", record_status)
        return {
            "status": status,
            "record_status": record_status,
            "message": message,
            "flags": [f"{f['code']}: {f['message']}" for f in stored["business_flags"]][:30],
            "review": review[:30],
            "record": record,
        }
''', [("body", ["get_final", "body"], "string"), ("status_code", ["get_final", "status_code"], "number"),
      ("review_action", ["review", "__action_id"], "string"),
      ("fix_action", ["fix", "__action_id"], "string"),
      ("fix_outcome", ["fix_body", "outcome"], "string"),
      ("fix_error", ["fix_body", "error"], "string"),
      ("manager_action", ["manager", "__action_id"], "string"),
      ("review_error", ["review_result", "error"], "string"),
      ("manager_error", ["manager_result", "error"], "string")],
    {"status": "string", "record_status": "string", "message": "string", "flags": "array[string]",
     "review": "array[string]", "record": "object"})

node("end", 7530, 300, {
    "outputs": [{"value_selector": sel, "value_type": vt, "variable": name} for name, sel, vt in [
        ("status", ["final", "status"], "string"),
        ("record_status", ["final", "record_status"], "string"),
        ("message", ["final", "message"], "string"),
        ("record_id", ["saved", "record_id"], "number"),
        ("flags", ["final", "flags"], "array[string]"),
        ("review", ["final", "review"], "array[string]"),
        ("is_valid", ["parse", "is_valid"], "boolean"),
        ("confidence_score", ["parse", "confidence_score"], "number"),
        ("violations", ["parse", "violations"], "array[string]"),
        ("revisions", ["parse", "revisions"], "number"),
        ("record", ["final", "record"], "object"),
    ]],
    "title": "End", "type": "end",
}, height=330)

# ---------------------------------------------------------------- edges
for a, b in [("start", "extract"), ("extract", "parse"), ("parse", "checks"), ("checks", "save"),
             ("save", "saved"), ("saved", "route")]:
    edge(a, b)
edge("route", "review", "needs_review")
edge("route", "load_approval", "pending_approval")
edge("route", "get_final", "false")
edge("review", "review_body", "approve")
edge("review", "review_body", "reject")
edge("review", "get_final", "__timeout")
edge("review_body", "input_ok")
edge("input_ok", "review_choice", "true")
edge("input_ok", "fix", "false")
edge("fix", "fix_body", "approve")
edge("fix", "fix_body", "reject")
edge("fix", "get_final", "__timeout")
edge("fix_body", "fix_ok")
edge("fix_ok", "review_choice", "true")
edge("fix_ok", "get_final", "false")
for a, b in [("review_choice", "review_patch"), ("review_patch", "review_result"),
             ("review_result", "need_manager")]:
    edge(a, b)
edge("need_manager", "load_approval", "true")
edge("need_manager", "get_final", "false")
for a, b in [("load_approval", "approval_view"), ("approval_view", "manager"),
             ("manager_body", "manager_patch"), ("manager_patch", "manager_result"),
             ("manager_result", "get_final"), ("get_final", "final"), ("final", "end")]:
    edge(a, b)
edge("manager", "manager_body", "approve")
edge("manager", "manager_body", "reject")
edge("manager", "get_final", "__timeout")

doc = {
    "app": {
        "description": "Accounts-payable process for one invoice or receipt (image or PDF): the "
        "self-correcting agent extracts it, rules and business checks route it, a reviewer "
        "corrects and approves it in a form when needed, and a manager signs off large amounts. "
        "Needs the invoice-agent API (docker compose up -d in the lowcode_agent repo).",
        "icon": "🧾", "icon_background": "#E4FBCC", "mode": "workflow",
        "name": "Invoice Extraction Agent", "use_icon_as_answer_icon": False,
    },
    "dependencies": [], "kind": "app", "version": "0.7.0",
    "workflow": {
        "conversation_variables": [], "environment_variables": [],
        "features": {
            "file_upload": {"enabled": False}, "opening_statement": "",
            "retriever_resource": {"enabled": False}, "sensitive_word_avoidance": {"enabled": False},
            "speech_to_text": {"enabled": False}, "suggested_questions": [],
            "suggested_questions_after_answer": {"enabled": False},
            "text_to_speech": {"enabled": False, "language": "", "voice": ""},
        },
        "graph": {"edges": edges, "nodes": nodes, "viewport": {"x": 0, "y": 0, "zoom": 0.3}},
    },
}


class Dumper(yaml.SafeDumper):
    pass


def _str(dumper, s):
    if "\n" in s:
        return dumper.represent_scalar("tag:yaml.org,2002:str", s, style="|")
    return dumper.represent_scalar("tag:yaml.org,2002:str", s)


Dumper.add_representer(str, _str)

HEADER = """\
# Dify workflow (DSL 0.7.0, Dify 1.21): the accounts-payable process around the extraction agent.
# Start → Extract → Parse → Business checks → Save record → Route by status:
#   auto_approved → Get final record → End
#   needs_review → Review invoice (Human Input form) → Build review → Input valid?
#                  invalid → Fix input (form) → Check fixed input → valid? (no: end, still in review)
#                  → Save review → Read review result → Manager needed? → manager path or the end
#   pending_approval → Load record → Approval summary → Manager approval (Human Input form)
#                  → Build decision → Save decision → Read decision result → Get final record
# Generated by dify/build_workflow.py: change that script and rerun it, don't edit this file.
"""


def render() -> str:
    return HEADER + yaml.dump(doc, Dumper=Dumper, allow_unicode=True, sort_keys=False, width=100)


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
    out.write_text(render())
    print(f"{len(nodes)} nodes, {len(edges)} edges -> {out}")
