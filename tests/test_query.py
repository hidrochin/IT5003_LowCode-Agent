"""Tests for the AP Assistant's query tools (src/routers/query.py)."""

import pytest
from fastapi.testclient import TestClient

from src import api
from src.business import BusinessFlag
from src.records import RecordStore
from src.schema import InvoiceData, LineItem


def inv(vendor, number, date, total, items=()):
    return InvoiceData(
        vendor_name=vendor, invoice_number=number, invoice_date=date, total_amount=total,
        subtotal=total, line_items=list(items),
    )


DUP = BusinessFlag(code="duplicate", severity="review", message="Possible duplicate of record(s) 1")
HIGH = BusinessFlag(code="high_amount", severity="approval", message="Total is high")
NEW = BusinessFlag(code="new_vendor", severity="info", message="First invoice from vendor")


@pytest.fixture
def store(tmp_path):
    s = RecordStore(tmp_path / "records.db")
    s.insert(inv("Cửa hàng Minh Anh", "001", "2026-11-03", 120000), "auto_approved",
             business_flags=[NEW])
    s.insert(inv("Cửa hàng Minh Anh", "001", "2026-11-03", 120000), "needs_review",
             business_flags=[DUP])
    s.insert(inv("Công ty ABC", "A-9", "2026-12-01", 25_000_000,
                 [LineItem(description="Laptop", quantity=1, unit_price=25_000_000,
                           amount=25_000_000)]),
             "pending_approval", business_flags=[HIGH, NEW])
    s.insert(inv("Công ty ABC", "A-10", "2026-12-15", 500000), "rejected")
    s.insert(inv(None, None, None, 30000), "reviewed")
    return s


@pytest.fixture
def client(store):
    api.app.dependency_overrides[api.get_store] = lambda: store
    yield TestClient(api.app)
    api.app.dependency_overrides.clear()


def test_search_all_newest_first(client):
    body = client.get("/query/records").json()
    assert body["matched"] == 5
    assert [r["id"] for r in body["rows"]] == [5, 4, 3, 2, 1]
    assert body["today"]


def test_search_filters(client):
    q = client.get
    assert [r["id"] for r in q("/query/records?status=needs_review").json()["rows"]] == [2]
    assert {r["id"] for r in q("/query/records?vendor=minh  ANH").json()["rows"]} == {1, 2}
    assert [r["id"] for r in q("/query/records?flag=duplicate").json()["rows"]] == [2]
    assert [r["id"] for r in q("/query/records?date_from=2026-12-01").json()["rows"]] == [4, 3]
    assert [r["id"] for r in q("/query/records?date_to=2026-11-30").json()["rows"]] == [2, 1]
    assert [r["id"] for r in q("/query/records?min_total=1000000").json()["rows"]] == [3]
    assert [r["id"] for r in q("/query/records?max_total=50000").json()["rows"]] == [5]
    body = q("/query/records?limit=2").json()
    assert body["matched"] == 5 and len(body["rows"]) == 2


def test_search_row_shape(client):
    row = client.get("/query/records?flag=high_amount").json()["rows"][0]
    assert row == {
        "id": 3, "status": "pending_approval", "vendor": "Công ty ABC", "invoice_number": "A-9",
        "invoice_date": "2026-12-01", "total": 25_000_000, "flags": ["high_amount", "new_vendor"],
        "broken_rules": [],
    }


def test_search_rejects_bad_values(client):
    assert client.get("/query/records?status=done").status_code == 422
    assert client.get("/query/records?limit=0").status_code == 422


def test_record_summary(client, store):
    store.update(2, status="rejected", actor="lan", action="reject", note="duplicate of #1")
    body = client.get("/query/records/2").json()
    assert body["status"] == "rejected"
    assert body["flags"] == ["Possible duplicate of record(s) 1"]
    assert body["history"] == [{
        "at": body["history"][0]["at"], "actor": "lan", "action": "reject",
        "status_change": "needs_review -> rejected", "changed_fields": [],
        "note": "duplicate of #1",
    }]
    assert body["allowed_actions"] == ["edit"]
    one = client.get("/query/records/3").json()
    assert one["line_item_count"] == 1 and one["line_items"][0]["description"] == "Laptop"
    assert one["allowed_actions"] == ["approve", "reject", "edit"]
    assert client.get("/query/records/1").json()["allowed_actions"] == ["reject", "edit"]


def test_record_summary_missing(client):
    assert client.get("/query/records/99").status_code == 404


def test_spend_by_vendor_skips_rejected(client):
    body = client.get("/query/spend").json()
    assert body["group_by"] == "vendor"
    assert body["groups"] == [
        {"key": "Công ty ABC", "total": 25_000_000, "count": 1},
        {"key": "Cửa hàng Minh Anh", "total": 240000, "count": 2},
        {"key": "(unknown)", "total": 30000, "count": 1},
    ]
    assert body["grand_total"] == 25_270_000 and body["count"] == 4
    assert "currencies" in body["note"]


def test_spend_month_status_and_filters(client):
    months = client.get("/query/spend?group_by=month").json()["groups"]
    assert [g["key"] for g in months] == ["(unknown)", "2026-11", "2026-12"]
    by_status = client.get("/query/spend?group_by=status").json()["groups"]
    assert by_status[0] == {"key": "pending_approval", "total": 25_000_000, "count": 1}
    rejected = client.get("/query/spend?status=rejected").json()
    assert rejected["grand_total"] == 500000
    dec = client.get("/query/spend?month=2026-12&vendor=abc").json()
    assert dec["grand_total"] == 25_000_000 and dec["count"] == 1
    assert client.get("/query/spend?top=1").json()["groups"] == [
        {"key": "Công ty ABC", "total": 25_000_000, "count": 1}
    ]


def test_spend_relative_months(client, store):
    from datetime import date, timedelta

    first = date.today().replace(day=1)
    this, last = first.strftime("%Y-%m"), (first - timedelta(days=1)).strftime("%Y-%m")
    store.insert(inv("Now", "N1", f"{this}-01", 70), "auto_approved")
    store.insert(inv("Before", "B1", f"{last}-01", 30), "auto_approved")
    assert client.get("/query/spend?month=this_month&vendor=now").json()["groups"] == [
        {"key": "Now", "total": 70, "count": 1}]
    assert client.get("/query/spend?month=last_month&vendor=before").json()["groups"] == [
        {"key": "Before", "total": 30, "count": 1}]
    assert client.get("/query/spend?month=this_month&vendor=before").json()["groups"] == []


def test_queue_overview(client):
    body = client.get("/query/queues").json()
    assert body["counts"] == {"auto_approved": 1, "needs_review": 1, "pending_approval": 1,
                              "reviewed": 1, "rejected": 1}
    [review] = body["needs_review"]
    assert review["id"] == 2 and review["reasons"] == ["Possible duplicate of record(s) 1"]
    [approval] = body["pending_approval"]
    assert approval["reasons"] == ["Total is high"]  # info flags are not reasons
    assert approval["waiting_hours"] >= 0


def test_operations_in_openapi():
    ops = {
        op["operationId"]
        for path in api.app.openapi()["paths"].values() for op in path.values()
    }
    assert {"search_records", "record_summary", "spend_summary", "queue_overview",
            "review_record"} <= ops
