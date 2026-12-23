"""Tests for the business checks and routing (src/business.py), the review workflow on the records
sink (statuses, review log, schema migration) and the /checks endpoint."""

import csv
import io
import json
import sqlite3
from datetime import date

import pytest
from fastapi.testclient import TestClient

from src import api, business
from src.records import RecordStore
from src.schema import InvoiceData, LineItem

TODAY = date(2026, 12, 23)


def make_invoice(**overrides) -> InvoiceData:
    """A clean, rule-consistent record below the approval threshold."""
    base = dict(
        vendor_name="Quán Cơm Bà Ba",
        invoice_number="HD-001",
        invoice_date="2026-12-15",
        line_items=[LineItem(description="Cơm tấm", quantity=2, unit_price=40000, amount=80000)],
        subtotal=80000,
        tax_amount=0,
        total_amount=80000,
    )
    base.update(overrides)
    return InvoiceData(**base)


def big_invoice(**overrides) -> InvoiceData:
    """Rule-consistent, total 30,000,000: above the default approval threshold."""
    item = LineItem(description="Máy lạnh", quantity=2, unit_price=15000000, amount=30000000)
    return make_invoice(**{"line_items": [item], "subtotal": 30000000, "total_amount": 30000000,
                           **overrides})


class Rec:
    """A stored record as the checks see it."""

    def __init__(self, id, record, status="auto_approved"):
        self.id, self.record, self.status = id, record, status


def codes(flags):
    return [f.code for f in flags]


# ---------------------------------------------------------------- checks


def test_clean_first_invoice_only_new_vendor_info():
    flags = business.check(make_invoice(), [], threshold=1e9, today=TODAY)
    assert codes(flags) == ["new_vendor"]
    assert flags[0].severity == "info"


def test_duplicate_by_vendor_and_number_normalized():
    stored = [Rec(1, make_invoice(vendor_name="  quán cơm   BÀ BA ", invoice_number="hd-001"))]
    flags = business.check(make_invoice(), stored, threshold=1e9, today=TODAY)
    assert codes(flags) == ["duplicate"]
    assert flags[0].severity == "review"
    assert flags[0].details["record_ids"] == [1]


def test_duplicate_ignores_rejected_and_self():
    stored = [Rec(1, make_invoice(), status="rejected"), Rec(2, make_invoice())]
    assert "duplicate" not in codes(business.check(make_invoice(), stored, exclude_id=2,
                                                   threshold=1e9, today=TODAY))
    # the rejected record does not make the vendor known either
    assert "new_vendor" in codes(business.check(make_invoice(), stored, exclude_id=2,
                                                threshold=1e9, today=TODAY))


def test_duplicate_without_number_uses_date_and_total():
    stored = [Rec(1, make_invoice(invoice_number=None))]
    same = make_invoice(invoice_number=None)
    assert "duplicate" in codes(business.check(same, stored, threshold=1e9, today=TODAY))
    other_total = make_invoice(invoice_number=None, total_amount=90000)
    assert "duplicate" not in codes(business.check(other_total, stored, threshold=1e9, today=TODAY))
    # different invoice numbers are different invoices, whatever the total
    stored = [Rec(1, make_invoice(invoice_number="HD-002"))]
    assert "duplicate" not in codes(business.check(make_invoice(), stored, threshold=1e9,
                                                   today=TODAY))


def test_high_amount_threshold_inclusive_and_env(monkeypatch):
    assert codes(business.check(make_invoice(), [Rec(1, make_invoice(invoice_number="X"))],
                                threshold=80000, today=TODAY)) == ["high_amount"]
    monkeypatch.setenv("APPROVAL_THRESHOLD", "50000")
    flag = business.check(make_invoice(), [], today=TODAY)[0]
    assert flag.code == "high_amount" and flag.severity == "approval"
    assert flag.details == {"total_amount": 80000, "threshold": 50000}
    monkeypatch.delenv("APPROVAL_THRESHOLD")
    assert business.approval_threshold() == 20_000_000


def test_future_date_with_one_day_tolerance():
    tomorrow = make_invoice(invoice_date="2026-12-24")
    assert "future_date" not in codes(business.check(tomorrow, [], threshold=1e9, today=TODAY))
    later = make_invoice(invoice_date="2026-12-25")
    assert "future_date" in codes(business.check(later, [], threshold=1e9, today=TODAY))
    # a malformed date is the validator's job, not a business flag
    bad = make_invoice(invoice_date="25/12/2026")
    assert "future_date" not in codes(business.check(bad, [], threshold=1e9, today=TODAY))


def test_missing_vendor_is_info_and_skips_duplicate():
    stored = [Rec(1, make_invoice(vendor_name=None))]
    flags = business.check(make_invoice(vendor_name=" "), stored, threshold=1e9, today=TODAY)
    assert codes(flags) == ["missing_vendor"]


# ---------------------------------------------------------------- routing


def flag(severity):
    return business.BusinessFlag(code="duplicate", severity=severity, message="m")


@pytest.mark.parametrize(
    "valid, conf, severities, expected",
    [
        (True, 1.0, [], "auto_approved"),
        (True, 1.0, ["info"], "auto_approved"),
        (True, 1.0, ["approval"], "pending_approval"),
        (True, 1.0, ["approval", "review"], "needs_review"),
        (False, 1.0, ["approval"], "needs_review"),
        (True, 0.75, [], "needs_review"),
    ],
)
def test_route(valid, conf, severities, expected):
    assert business.route(valid, conf, [flag(s) for s in severities], 0.8) == expected


def test_status_after_approve():
    approval = [flag("approval")]
    assert business.status_after_approve("needs_review", approval) == "pending_approval"
    assert business.status_after_approve("pending_approval", approval) == "reviewed"
    assert business.status_after_approve("needs_review", [flag("info")]) == "reviewed"


# ---------------------------------------------------------------- records sink


def test_update_appends_review_log_with_field_diff(tmp_path):
    store = RecordStore(tmp_path / "r.db")
    rec = store.insert(make_invoice(total_amount=5), "needs_review")
    assert rec.review_log == [] and rec.business_flags == []
    out = store.update(rec.id, status="reviewed", fields={"total_amount": 80000},
                       actor="lan", action="approve", note="checked")
    assert out.is_valid
    [entry] = out.review_log
    assert entry.actor == "lan" and entry.action == "approve" and entry.note == "checked"
    assert (entry.from_status, entry.to_status) == ("needs_review", "reviewed")
    assert entry.changed == {"total_amount": [5, 80000]}
    again = store.update(rec.id, action="edit")
    assert len(again.review_log) == 2 and again.review_log[1].changed == {}
    assert again.review_log[1].to_status == "reviewed"
    assert store.delete(rec.id) and store.get(rec.id) is None and not store.delete(rec.id)


def test_old_database_is_migrated(tmp_path):
    path = tmp_path / "old.db"
    RecordStore(path).insert(make_invoice(), "auto_approved")
    with sqlite3.connect(path) as db:  # simulate the first schema: drop the new columns
        db.execute("ALTER TABLE records DROP COLUMN business_flags")
        db.execute("ALTER TABLE records DROP COLUMN review_log")
    store = RecordStore(path)
    [rec] = store.list()
    assert rec.business_flags == [] and rec.review_log == []
    assert store.update(rec.id, action="edit").review_log[0].action == "edit"


# ---------------------------------------------------------------- API


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.delenv("REVIEW_THRESHOLD", raising=False)
    monkeypatch.delenv("APPROVAL_THRESHOLD", raising=False)
    store = RecordStore(tmp_path / "records.db")
    api.app.dependency_overrides[api.get_store] = lambda: store
    yield TestClient(api.app)
    api.app.dependency_overrides.clear()


def result_json(inv: InvoiceData) -> dict:
    """An /extract-style result for a rule-consistent invoice."""
    return {"data": inv.model_dump(), "is_valid": True, "confidence_score": 1.0,
            "iterations_used": 0, "validation_errors": [], "needs_review": False,
            "status": "auto_approved", "review_threshold": 0.8, "source": "a.png"}


def test_checks_endpoint_routes_without_storing(client):
    r = client.post("/checks", json={"result": result_json(make_invoice())})
    assert r.status_code == 200
    body = r.json()
    assert body["route"] == "auto_approved" and body["needs_review"] is False
    assert [f["code"] for f in body["flags"]] == ["new_vendor"]
    assert body["messages"] == [body["flags"][0]["message"]]
    assert client.get("/records").json() == []

    big = client.post("/checks", json={"result": json.dumps(result_json(big_invoice()))}).json()
    assert big["route"] == "pending_approval" and big["needs_approval"] is True

    broken = client.post("/checks", json={"record": make_invoice(total_amount=5).model_dump()})
    assert broken.json()["route"] == "needs_review"
    assert client.post("/checks", json={}).status_code == 422


def test_records_route_flags_and_duplicate(client):
    first = client.post("/records", json={"result": result_json(make_invoice())}).json()
    assert first["status"] == "auto_approved"
    assert [f["code"] for f in first["business_flags"]] == ["new_vendor"]

    dup = client.post("/records", json={"result": result_json(make_invoice())}).json()
    assert dup["status"] == "needs_review"
    assert [f["code"] for f in dup["business_flags"]] == ["duplicate"]
    assert dup["business_flags"][0]["details"]["record_ids"] == [first["id"]]
    # /checks on a stored record excludes the record itself
    recheck = client.post("/checks", json={"record": make_invoice().model_dump(),
                                           "record_id": first["id"]}).json()
    assert [f["code"] for f in recheck["flags"]] == ["duplicate"]  # still the other one

    big = client.post("/records", json={"result": result_json(big_invoice(invoice_number="HD-9"))})
    assert big.json()["status"] == "pending_approval"
    # an explicit status still wins
    forced = client.post("/records", json={"result": result_json(big_invoice(invoice_number="HD-8")),
                                           "status": "auto_approved"})
    assert forced.json()["status"] == "auto_approved"


def test_review_actions_and_approval_after_review(client):
    # rule-invalid and above the threshold: review first, then a manager
    bad_big = big_invoice(total_amount=31000000)
    rid = client.post("/records", json={"result": result_json(bad_big)}).json()["id"]
    assert client.get(f"/records/{rid}").json()["status"] == "needs_review"

    rec = client.patch(f"/records/{rid}", json={"action": "approve", "actor": "lan",
                                                "fields": {"total_amount": 30000000}}).json()
    assert rec["status"] == "pending_approval" and rec["is_valid"] is True
    rec = client.patch(f"/records/{rid}", json={"action": "approve", "actor": "manager"}).json()
    assert rec["status"] == "reviewed"
    assert [(e["actor"], e["action"], e["from_status"], e["to_status"]) for e in rec["review_log"]] == [
        ("lan", "approve", "needs_review", "pending_approval"),
        ("manager", "approve", "pending_approval", "reviewed"),
    ]
    assert rec["review_log"][0]["changed"] == {"total_amount": [31000000, 30000000]}

    other = client.post("/records", json={"record": make_invoice(invoice_number="HD-7").model_dump()})
    oid = other.json()["id"]
    edited = client.patch(f"/records/{oid}", json={"action": "edit", "fields": {"vendor_name": "X"}})
    assert edited.json()["status"] == "needs_review"  # edit keeps the status
    assert [f["code"] for f in edited.json()["business_flags"]] == ["new_vendor"]  # re-checked
    assert client.patch(f"/records/{oid}", json={"action": "reject"}).json()["status"] == "rejected"
    assert client.patch(f"/records/{oid}", json={"status": "needs_review"}).json()["review_log"][-1][
        "action"] == "set_status"
    # Dify Custom Tool style: unset parameters arrive as ""
    assert client.patch(f"/records/{oid}", json={"action": "", "status": "", "fields": ""}).json()[
        "status"] == "reviewed"
    assert client.patch(f"/records/{oid}", json={"action": "approve", "status": "reviewed"}
                        ).status_code == 422
    assert client.patch(f"/records/{oid}", json={"action": "pay"}).status_code == 422
    assert client.patch(f"/records/{oid}", json={"fields": {"colour": "red"}}).status_code == 422


def test_csv_has_business_flags(client):
    client.post("/records", json={"result": result_json(make_invoice())})
    rows = list(csv.DictReader(io.StringIO(client.get("/records.csv").content.decode("utf-8-sig"))))
    assert json.loads(rows[0]["business_flags"])[0]["code"] == "new_vendor"
