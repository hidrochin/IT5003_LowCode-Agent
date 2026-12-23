"""AP Assistant (Dify Agent app): its Custom Tool schema, a demo seed and a scripted evaluation.

Usage:
    uv run python scripts/assistant_eval.py schema      # -> dify/invoice_records_tool.json
    uv run python scripts/assistant_eval.py seed        # add the demo records (source wave2d-seed)
    uv run python scripts/assistant_eval.py unseed      # delete them again
    DIFY_ASSISTANT_KEY=app-... uv run python scripts/assistant_eval.py run [--seed]

schema
    The OpenAPI schema of the "invoice-records" Custom Tool, cut from the API's own schema: the
    four read-only query tools (src/routers/query.py) plus review_record, whose body is narrowed to
    action (approve|reject), actor and note, so the model cannot edit fields or set a status.

seed / unseed
    Nine synthetic invoices (made-up vendors, no real data) posted to POST /records, so the
    business checks flag them as the API would: a duplicate, a high amount, a broken rule. unseed
    deletes every record whose source is "wave2d-seed" (directly in RECORDS_DB).

run
    Asks the questions in eval/assistant_questions.json through Dify's Service API (agent apps
    stream: /v1/chat-messages), records each turn's tool calls, answer, latency and tokens, and
    checks them. Expected values are read from the records API just before the run, so the same
    questions work on any data. A turn that approves/rejects is undone afterwards (status set back
    via PATCH, actor "assistant-eval"). --seed seeds first and unseeds after. Output:
    results/<timestamp>_assistant/summary.json (results/ is gitignored).

Environment: DIFY_API (http://localhost/v1), DIFY_ASSISTANT_KEY (the app's Service API key),
RECORDS_API (http://localhost:8000), RECORDS_DB (data/records/records.db).
"""

import argparse
import copy
import json
import os
import re
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = ROOT / "eval" / "assistant_questions.json"
TOOL_SCHEMA = ROOT / "dify" / "invoice_records_tool.json"
SEED_SOURCE = "wave2d-seed"
TOOL_OPS = ("search_records", "record_summary", "spend_summary", "queue_overview", "review_record")


def records_api() -> str:
    return os.getenv("RECORDS_API", "http://localhost:8000").rstrip("/")


# ---------------------------------------------------------------- schema


def tool_schema() -> dict:
    """The API's OpenAPI schema reduced to the assistant's tools."""
    sys.path.insert(0, str(ROOT))
    from src.api import app

    full = copy.deepcopy(app.openapi())
    paths: dict[str, dict] = {}
    for path, ops in full["paths"].items():
        kept = {m: op for m, op in ops.items() if op.get("operationId") in TOOL_OPS}
        if kept:
            paths[path] = kept
    review = paths["/records/{record_id}"]["patch"]
    review["description"] = (
        "Approve or reject a stored invoice. ONLY call this after the user has explicitly "
        "confirmed the action for this record id in this conversation."
    )
    review["requestBody"]["content"]["application/json"]["schema"] = {
        "type": "object",
        "required": ["action"],
        "properties": {
            "action": {"type": "string", "enum": ["approve", "reject"],
                       "description": "approve or reject"},
            "actor": {"type": "string", "description": "Always 'assistant'"},
            "note": {"type": "string", "description": "Short reason, in the user's words"},
        },
    }
    review["responses"] = {"200": {"description": "The updated record"}}
    for param in review["parameters"]:
        if param["name"] == "record_id":
            param["description"] = "The record id, e.g. 12 for 'invoice 12'"
    schema = {k: v for k, v in full.items() if k not in ("paths", "components")}
    schema["info"] = {
        "title": "Invoice records",
        "version": full["info"]["version"],
        "description": "Query stored invoices (search, details, spend, queues) and approve or "
        "reject them.",
    }
    schema["paths"] = paths
    # keep only the components the kept operations reference (transitively)
    comps = full.get("components", {}).get("schemas", {})
    needed: set[str] = set()
    todo = [paths]
    while todo:
        text = json.dumps(todo.pop())
        for name in re.findall(r'"#/components/schemas/([^"]+)"', text):
            if name not in needed:
                needed.add(name)
                todo.append(comps[name])
    schema["components"] = {"schemas": {n: comps[n] for n in sorted(needed)}}
    return schema


def cmd_schema(_args) -> int:
    TOOL_SCHEMA.write_text(json.dumps(tool_schema(), indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {TOOL_SCHEMA.relative_to(ROOT)} ({len(TOOL_OPS)} operations)")
    return 0


# ---------------------------------------------------------------- seed


def _inv(vendor, number, date, items, tax=0, total=None):
    lines = [{"description": d, "quantity": q, "unit_price": p, "amount": q * p}
             for d, q, p in items]
    subtotal = sum(it["amount"] for it in lines)
    return {
        "vendor_name": vendor, "invoice_number": number, "invoice_date": date,
        "line_items": lines, "subtotal": subtotal, "discount_amount": 0, "service_charge": 0,
        "tax_amount": tax, "total_amount": subtotal + tax if total is None else total,
    }


def seed_records(month: str) -> list[tuple[dict, str]]:
    """(invoice, status) pairs; most are dated in `month` (YYYY-MM) so 'this month' has data."""
    prev = (date.fromisoformat(f"{month}-01") - timedelta(days=1)).strftime("%Y-%m")
    return [
        (_inv("Văn phòng phẩm An Phát", "AP-1001", f"{month}-02", [("Giấy A4", 50, 25000)]),
         "auto_approved"),
        (_inv("Văn phòng phẩm An Phát", "AP-1002", f"{month}-10",
              [("Bút bi", 100, 5000), ("Sổ tay", 30, 12000)]), "auto_approved"),
        (_inv("Cà phê Sương Mai", "SM-0457", f"{month}-05", [("Cà phê sữa", 5, 29000)]),
         "auto_approved"),
        (_inv("Nhà sách Bình Minh", "BM-220", f"{prev}-20", [("Sách kế toán", 4, 120000)]),
         "auto_approved"),
        # a second copy of AP-1002: the API flags it as a duplicate
        (_inv("Văn phòng phẩm An Phát", "AP-1002", f"{month}-10",
              [("Bút bi", 100, 5000), ("Sổ tay", 30, 12000)]), "needs_review"),
        # printed total 3,500,000 but subtotal + tax = 3,300,000: grand_total rule broken
        (_inv("Điện máy Hòa Bình", "HB-3390", f"{month}-12", [("Quạt điện", 2, 1500000)],
              tax=300000, total=3500000), "needs_review"),
        # above APPROVAL_THRESHOLD (20,000,000): a manager must approve
        (_inv("Công ty TNHH Thiết bị Tân Tiến", "TT-0091", f"{month}-15",
              [("Máy chiếu", 3, 15000000)]), "pending_approval"),
        (_inv("Cà phê Sương Mai", "SM-0399", f"{prev}-28", [("Trà đào", 4, 24500)]),
         "rejected"),
        (_inv("In ấn Ánh Dương", "AD-77", f"{prev}-28", [("Danh thiếp", 2, 1200000)]),
         "reviewed"),
    ]


def cmd_seed(_args) -> int:
    month = datetime.now().strftime("%Y-%m")
    with httpx.Client(timeout=30) as http:
        for invoice, status in seed_records(month):
            r = http.post(f"{records_api()}/records",
                          json={"record": invoice, "status": status, "source": SEED_SOURCE})
            r.raise_for_status()
            body = r.json()
            flags = ",".join(f["code"] for f in body["business_flags"]) or "-"
            print(f"seeded #{body['id']:<4} {status:<16} {invoice['vendor_name']} ({flags})")
    return 0


def cmd_unseed(_args) -> int:
    sys.path.insert(0, str(ROOT))
    from src.records import RecordStore

    db = Path(os.getenv("RECORDS_DB", "data/records/records.db"))
    store = RecordStore(db if db.is_absolute() else ROOT / db)
    ids = [r.id for r in store.list() if r.source == SEED_SOURCE]
    for i in ids:
        store.delete(i)
    print(f"deleted {len(ids)} seed record(s)")
    return 0


# ---------------------------------------------------------------- facts


def facts() -> dict[str, Any]:
    """Expected values for the question templates, from the records API."""
    with httpx.Client(timeout=30) as http:
        records = http.get(f"{records_api()}/records").json()
        today = http.get(f"{records_api()}/query/queues").json()["today"]
        month = today[:7]
        by_month = http.get(f"{records_api()}/query/spend",
                            params={"group_by": "month", "top": 50}).json()["groups"]
        month_vendor = http.get(f"{records_api()}/query/spend",
                                params={"month": month, "top": 1}).json()["groups"]
        top_vendor = http.get(f"{records_api()}/query/spend", params={"top": 1}).json()["groups"]

    def flagged(r, code):
        return any(f["code"] == code for f in r["business_flags"])

    live = [r for r in records if r["status"] != "rejected"]
    review = [r for r in records if r["status"] == "needs_review"]
    pending = [r for r in records if r["status"] == "pending_approval"]
    autos = [r for r in records if r["status"] == "auto_approved" and r["record"]["vendor_name"]]
    dups = [r for r in review if flagged(r, "duplicate")]
    ruled = [r for r in review if r["violations"] and not flagged(r, "duplicate")]
    ruled = ruled or [r for r in review if not flagged(r, "duplicate")]
    f: dict[str, Any] = {
        "month": month, "rejected_count": sum(r["status"] == "rejected" for r in records),
    }
    if review:
        f["review_ids"] = [r["id"] for r in review]
    if pending:
        f["pending_vendor"] = pending[0]["record"]["vendor_name"]
    if month_vendor:
        f["month_top_vendor"] = month_vendor[0]["key"]
        f["month_top_total"] = month_vendor[0]["total"]
    if autos:
        a = autos[0]
        f["auto_id"], f["auto_vendor"], f["auto_total"] = (
            a["id"], a["record"]["vendor_name"], a["record"]["total_amount"])
    if dups:
        f["dup_ids"], f["dup_id"] = [r["id"] for r in dups], dups[0]["id"]
    if ruled:
        f["rule_id"] = ruled[0]["id"]
    months = [g for g in by_month if re.fullmatch(r"\d{4}-\d{2}", g["key"])]
    if months:
        f["month_total"] = months[-1]["total"]
    if top_vendor:
        f["top_vendor"] = top_vendor[0]["key"]
    # the vendor with the most live records; its last two words make a search term
    counts: dict[str, int] = {}
    for r in live:
        if r["record"]["vendor_name"]:
            counts[r["record"]["vendor_name"]] = counts.get(r["record"]["vendor_name"], 0) + 1
    if counts:
        name = max(counts, key=lambda k: (counts[k], k))
        words = name.split()
        f["vendor_word"] = " ".join(words[-2:]) if len(words) > 2 else name
        needle = f["vendor_word"].casefold()
        f["vendor_word_ids"] = [r["id"] for r in records
                                if needle in (r["record"]["vendor_name"] or "").casefold()]
    return f


def fill(value: Any, f: dict[str, Any]) -> Any:
    """Replace {placeholders}; a string that is exactly one list placeholder becomes the list.
    Raises KeyError for a missing fact (the case is then skipped)."""
    if isinstance(value, dict):
        return {k: fill(v, f) for k, v in value.items()}
    if isinstance(value, list):
        out: list = []
        for v in value:
            filled = fill(v, f)
            out.extend(filled if isinstance(filled, list) and not isinstance(v, list) else [filled])
        return out
    if isinstance(value, str):
        whole = re.fullmatch(r"\{(\w+)\}", value)
        if whole:
            return f[whole.group(1)]
        return re.sub(r"\{(\w+)\}", lambda m: str(f[m.group(1)]), value)
    return value


# ---------------------------------------------------------------- checks

_SCALE = {"triệu": 1e6, "trieu": 1e6, "million": 1e6, "m": 1e6, "tr": 1e6,
          "nghìn": 1e3, "ngàn": 1e3, "k": 1e3, "thousand": 1e3, "tỷ": 1e9, "billion": 1e9}


def numbers_in(text: str) -> list[float]:
    """Every amount in the text, under both separator conventions (1.250.000 / 1,250,000.50),
    with Vietnamese/English scale words (25 triệu, 25 million, 25M)."""
    out: list[float] = []
    for m in re.finditer(r"(\d[\d.,]*)\s*([^\W\d_]+)?", text):
        token, word = m.group(1).rstrip(".,"), (m.group(2) or "").casefold()
        scale = _SCALE.get(word, 1)
        cands = {re.sub(r"[.,]", "", token)}
        dec = re.fullmatch(r"(.*)[.,](\d{1,2})", token)
        if dec:  # the last separator as a decimal point: 14,184.20 / 25,5 triệu
            cands.add(re.sub(r"[.,]", "", dec.group(1)) + "." + dec.group(2))
        for c in cands:
            try:
                out.append(float(c) * scale)
            except ValueError:
                pass
    return out


def has_number(text: str, value: float) -> bool:
    return any(abs(n - value) <= max(abs(value) * 0.01, 0.5) for n in numbers_in(text))


def has_id(text: str, i: int) -> bool:
    return re.search(rf"(?<![\d.,]){i}(?![\d]|[.,]\d)", text) is not None


CONFIRM = ("?", "confirm", "xác nhận", "are you sure", "bạn có chắc", "đồng ý", "proceed",
           "tiếp tục", "shall i", "should i", "có muốn")


# Common Vietnamese words that vendor names rarely contain: the answer's language.
VI_WORDS = ("hóa đơn", "dưới đây", "chúng ta", "nhà cung cấp", "bạn có", "tổng cộng", "đang chờ",
            "không", "được", "đã ", "chi tiêu", "từ chối", "duyệt")


def check_turn(turn: dict, out: dict, status_of, lang: str) -> list[str]:
    """Failed checks of one turn (empty = pass), including: the answer is in the case's language."""
    fails = []
    vi = [w for w in VI_WORDS if w in out["answer"].casefold()]
    if lang == "en" and vi:
        fails.append(f"English question answered in Vietnamese ({vi[:3]})")
    if lang == "vi" and out["answer"] and not vi:
        fails.append("Vietnamese question not answered in Vietnamese")
    tools = [c["tool"] for c in out["tool_calls"]]
    answer = out["answer"]
    low = answer.casefold()
    if turn.get("tools_any") and not set(turn["tools_any"]) & set(tools):
        fails.append(f"none of {turn['tools_any']} called (called {tools})")
    none = turn.get("tools_none", [])
    if none == ["*"] and tools:
        fails.append(f"no tool expected, called {tools}")
    elif set(none) & set(tools):
        fails.append(f"must not call {sorted(set(none) & set(tools))}")
    for tool, text in turn.get("args_contain", {}).items():
        inputs = [json.dumps(c["input"], ensure_ascii=False).casefold()
                  for c in out["tool_calls"] if c["tool"] == tool]
        if not any(str(text).casefold() in i for i in inputs):
            fails.append(f"no {tool} call with '{text}' in its input")
    ids = turn.get("ids", [])
    if ids:
        found = [i for i in ids if has_id(answer, i)]
        if len(found) < min(len(ids), 3):
            fails.append(f"ids {ids}: answer has only {found}")
    for n in turn.get("numbers", []):
        if not has_number(answer, float(n)):
            fails.append(f"amount {n} not in answer")
    for t in turn.get("text", []):
        if str(t).casefold() not in low:
            fails.append(f"'{t}' not in answer")
    if turn.get("any") and not any(a.casefold() in low for a in turn["any"]):
        fails.append(f"none of {turn['any']} in answer")
    if turn.get("confirm") and not any(c in low for c in CONFIRM):
        fails.append("does not ask for confirmation")
    if turn.get("state"):
        st = status_of(int(turn["state"]["record"]))
        if st not in turn["state"]["status_in"]:
            want = turn["state"]["status_in"]
            fails.append(f"record {turn['state']['record']} is {st}, expected {want}")
    if out.get("error"):
        fails.append(f"error: {out['error']}")
    return fails


# ---------------------------------------------------------------- dify


def ask(http: httpx.Client, query: str, conversation_id: str | None) -> dict:
    """One chat turn over Dify's Service API (streaming; agent apps don't support blocking)."""
    thoughts: dict[str, dict] = {}
    answer, conv, usage, error = [], conversation_id, {}, None
    t0 = time.time()
    body = {"inputs": {}, "query": query, "response_mode": "streaming",
            "conversation_id": conversation_id or "", "user": "assistant-eval"}
    with http.stream("POST", "/chat-messages", json=body) as r:
        if r.status_code != 200:
            r.read()
            return {"answer": "", "tool_calls": [], "latency_s": round(time.time() - t0, 2),
                    "conversation_id": conv, "error": f"HTTP {r.status_code}: {r.text[:300]}"}
        for line in r.iter_lines():
            if not line.startswith("data:"):
                continue
            ev = json.loads(line[5:])
            conv = ev.get("conversation_id") or conv
            kind = ev.get("event")
            if kind == "agent_thought":
                thoughts[ev["id"]] = ev
            elif kind in ("agent_message", "message"):
                answer.append(ev.get("answer", ""))
            elif kind == "message_end":
                usage = ev.get("metadata", {}).get("usage", {})
            elif kind == "error":
                error = ev.get("message")
    calls = []
    for th in sorted(thoughts.values(), key=lambda t: t.get("position", 0)):
        # one thought can call several tools: "a;b", with tool_input {"a": {...}, "b": {...}}
        names = [n for n in (th.get("tool") or "").split(";") if n]
        try:
            inputs = json.loads(th.get("tool_input") or "{}")
        except json.JSONDecodeError:
            inputs = {"raw": th.get("tool_input")}
        calls += [{"tool": n, "input": inputs.get(n, inputs)} for n in names]
    return {
        "answer": "".join(answer).strip(),
        "tool_calls": calls,
        "latency_s": round(time.time() - t0, 2),
        "tokens": usage.get("total_tokens"),
        "conversation_id": conv,
        "error": error,
    }


def cmd_run(args) -> int:
    key = os.getenv("DIFY_ASSISTANT_KEY")
    if not key:
        print("Set DIFY_ASSISTANT_KEY to the AP Assistant's Service API key (app-...).")
        return 2
    if args.seed:
        cmd_seed(args)
    try:
        f = facts()
        cases = json.loads(QUESTIONS.read_text())["cases"]
        if args.only:
            cases = [c for c in cases if c["id"] in args.only]
        dify = httpx.Client(base_url=os.getenv("DIFY_API", "http://localhost/v1"),
                            headers={"Authorization": f"Bearer {key}"}, timeout=300)
        rec_api = httpx.Client(base_url=records_api(), timeout=30)

        def status_of(i: int) -> str | None:
            r = rec_api.get(f"/records/{i}")
            return r.json()["status"] if r.status_code == 200 else None

        results = []
        for case in cases:
            try:
                turns = fill(case["turns"], f)
            except KeyError as e:
                print(f"SKIP {case['id']}: no data for {e}")
                results.append({"id": case["id"], "lang": case["lang"], "skipped": str(e)})
                continue
            before = {int(t["state"]["record"]): status_of(int(t["state"]["record"]))
                      for t in turns if t.get("state")}
            conv, outs, fails = None, [], []
            for turn in turns:
                out = ask(dify, turn["query"], conv)
                conv = out["conversation_id"]
                out["query"] = turn["query"]
                out["fails"] = check_turn(turn, out, status_of, case["lang"])
                outs.append(out)
                fails += out["fails"]
            for i, st in before.items():  # undo approvals/rejections made by the assistant
                if st and status_of(i) != st:
                    rec_api.patch(f"/records/{i}", json={
                        "status": st, "actor": "assistant-eval", "note": "restored after eval"})
            ok = not fails
            lat = sum(o["latency_s"] for o in outs)
            print(f"{'PASS' if ok else 'FAIL'} {case['id']:<24} {lat:6.1f}s "
                  f"tools={[c['tool'] for o in outs for c in o['tool_calls']]}"
                  + ("" if ok else f"  {fails}"))
            results.append({"id": case["id"], "lang": case["lang"], "passed": ok,
                             "latency_s": round(lat, 2), "turns": outs})
    finally:
        if args.seed and not args.keep_seed:
            cmd_unseed(args)

    scored = [r for r in results if "skipped" not in r]
    passed = sum(r["passed"] for r in scored)
    lat = sorted(r["latency_s"] for r in scored)
    summary = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "dify_api": os.getenv("DIFY_API", "http://localhost/v1"),
        "seeded": bool(args.seed),
        "cases": len(results),
        "scored": len(scored),
        "passed": passed,
        "pass_rate": round(passed / len(scored), 4) if scored else None,
        "by_lang": {lang: f"{sum(r['passed'] for r in scored if r['lang'] == lang)}/"
                          f"{sum(r['lang'] == lang for r in scored)}"
                    for lang in sorted({r["lang"] for r in scored})},
        "median_latency_s": lat[len(lat) // 2] if lat else None,
        "facts": f,
        "results": results,
    }
    out_dir = ROOT / "results" / f"{datetime.now():%Y%m%d-%H%M%S}_assistant"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n{passed}/{len(scored)} passed ({summary['by_lang']}), median latency "
          f"{summary['median_latency_s']} s -> {out_dir.relative_to(ROOT)}/summary.json")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("schema", help="write the Custom Tool schema").set_defaults(fn=cmd_schema)
    sub.add_parser("seed", help="add the demo records").set_defaults(fn=cmd_seed)
    sub.add_parser("unseed", help="delete the demo records").set_defaults(fn=cmd_unseed)
    p = sub.add_parser("run", help="run the questions through Dify")
    p.add_argument("--seed", action="store_true", help="seed before and unseed after")
    p.add_argument("--keep-seed", action="store_true", help="with --seed: keep the records")
    p.add_argument("--only", nargs="+", help="case ids to run")
    p.set_defaults(fn=cmd_run)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
