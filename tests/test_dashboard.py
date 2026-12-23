"""Tests for the operations dashboard (src/routers/dashboard.py): GET /dashboard on a temporary
records store seeded with every status, business flags and review-log corrections."""

from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from src import api
from src.business import BusinessFlag
from src.records import RecordStore
from src.routers import dashboard
from src.schema import InvoiceData, LineItem

STATS = {"calls": 2, "prompt_tokens": 1000, "completion_tokens": 200, "latency_s": 8.0}


def invoice(vendor, number, total, date="2026-12-01"):
    return InvoiceData(
        vendor_name=vendor, invoice_number=number, invoice_date=date,
        line_items=[LineItem(description="Hàng", quantity=1, unit_price=total, amount=total)],
        subtotal=total, tax_amount=0, total_amount=total,
    )


def extraction(rules=()):
    return {"stats": STATS,
            "validation_errors": [{"rule": r, "fields": [], "message": ""} for r in rules]}


@pytest.fixture
def store(tmp_path):
    return RecordStore(tmp_path / "records.db")


@pytest.fixture
def client(store):
    api.app.dependency_overrides[api.get_store] = lambda: store
    yield TestClient(api.app)
    api.app.dependency_overrides.clear()


@pytest.fixture
def seeded(store):
    store.insert(invoice("Quán Cơm Bà Ba", "HD-1", 110000), "auto_approved",
                 extraction=extraction())
    store.insert(invoice("Quán Cơm Bà Ba", "HD-2", 90000, "2026-11-15"), "auto_approved",
                 extraction=extraction())
    store.insert(invoice("Nitori", "N-7", 5090000), "needs_review",
                 extraction=extraction(["subtotal_sum"]),
                 business_flags=[BusinessFlag(code="new_vendor", severity="info", message="x")])
    big = store.insert(invoice("Công ty <ABC>", "C-1", 25000000), "pending_approval",
                       extraction=extraction(),
                       business_flags=[BusinessFlag(code="high_amount", severity="approval",
                                                    message="x")])
    fixed = store.insert(invoice("Nitori", "N-8", 1000), "needs_review",
                         extraction=extraction(["line_item_math"]))
    store.update(fixed.id, status="reviewed", fields={"total_amount": 1200}, actor="lan",
                 action="approve")
    dup = store.insert(invoice("Quán Cơm Bà Ba", "HD-1", 110000), "needs_review",
                       extraction=extraction(),
                       business_flags=[BusinessFlag(code="duplicate", severity="review",
                                                    message="x")])
    store.update(dup.id, status="rejected", actor="lan", action="reject")
    return big


def test_empty_state(client):
    r = client.get("/dashboard")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "No invoices processed yet" in r.text
    assert '<meta http-equiv="refresh" content="30">' in r.text


def test_refresh_can_be_turned_off(client):
    assert "http-equiv" not in client.get("/dashboard?refresh=0").text


def test_seeded_numbers(client, seeded):
    html = client.get("/dashboard?refresh=0").text
    assert "Invoices processed" in html and ">6<" in html
    assert "33%" in html  # 2 of 6 auto-approved
    assert "2 auto-approved" in html
    # every status appears with its label, flags and rules with readable names
    for label in ("Auto-approved", "Needs review", "Pending approval", "Reviewed", "Rejected"):
        assert label in html
    assert "Items sum to subtotal" in html and "Line-item math" in html
    assert "High amount (manager)" in html and "Possible duplicate" in html
    # human corrections from the review log
    assert "total_amount" in html
    # spend excludes the rejected duplicate: Bà Ba = 110000 + 90000
    assert "200,000 · 2" in html
    assert "2026-12" in html and "2026-11" in html
    assert "mix currencies" in html
    # cost per invoice, records table links
    assert "8.0 s" in html and "2.00 calls" in html and "1,200 tokens" in html
    assert f'href="/records/{seeded.id}"' in html


def test_text_is_escaped(client, seeded):
    html = client.get("/dashboard?refresh=0").text
    assert "Công ty &lt;ABC&gt;" in html and "<ABC>" not in html


def test_not_in_openapi(client):
    assert "/dashboard" not in client.get("/openapi.json").json()["paths"]


def test_age_and_money_formatting():
    assert dashboard._age(0.5) == "30 min"
    assert dashboard._age(5) == "5.0 h"
    assert dashboard._age(72) == "3.0 d"
    assert dashboard._money(1250000) == "1,250,000"
    assert dashboard._money(14184.2) == "14,184.20"
    assert dashboard._money(None) == "–"


def test_render_is_pure():
    now = datetime(2026, 12, 23, tzinfo=timezone.utc)
    html = dashboard.render([], refresh=0, now=now)
    assert "2026-12-23 00:00 UTC" in html
