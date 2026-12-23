"""Tests for the operational statistics (src/stats.py) and GET /stats."""

from datetime import datetime, timezone

from fastapi.testclient import TestClient

from src import api, stats
from src.business import BusinessFlag
from src.records import RecordStore, ReviewLogEntry, StoredRecord
from src.schema import InvoiceData, RuleViolation

NOW = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)


def rec(id, status="auto_approved", created="2026-12-23T10:00:00+00:00", vendor="A",
        date="2026-12-01", total=100.0, extraction=None, violations=(), flags=(), log=()):
    return StoredRecord(
        id=id, created_at=created, updated_at=created, status=status, is_valid=not violations,
        confidence_score=1.0,
        record=InvoiceData(vendor_name=vendor, invoice_date=date, total_amount=total),
        violations=[RuleViolation(rule=r, fields=[], message="") for r in violations],
        business_flags=[BusinessFlag(code=c, severity="info", message="") for c in flags],
        review_log=list(log), extraction=extraction,
    )


def extraction(calls, tokens, latency, rules=()):
    return {"stats": {"calls": calls, "prompt_tokens": tokens, "completion_tokens": 10,
                      "latency_s": latency},
            "validation_errors": [{"rule": r, "fields": [], "message": ""} for r in rules]}


def test_empty():
    s = stats.compute([], now=NOW)
    assert s.total == 0 and s.straight_through_rate is None
    assert s.by_status == {"auto_approved": 0, "needs_review": 0, "pending_approval": 0,
                           "reviewed": 0, "rejected": 0}
    assert s.review_queue.size == 0 and s.review_queue.oldest_age_hours is None
    assert s.cost.records == 0 and s.cost.mean_calls is None
    assert s.spend_by_vendor == [] and s.spend_by_month == []


def test_compute():
    edit = ReviewLogEntry(at="t", action="approve", from_status="needs_review",
                          to_status="reviewed", changed={"total_amount": [1, 2], "vendor_name": ["a", "b"]})
    records = [
        rec(1, extraction=extraction(1, 100, 2.0), flags=["new_vendor"]),
        rec(2, status="needs_review", created="2026-12-23T06:00:00+00:00", vendor="B",
            total=300, extraction=extraction(3, 300, 6.0, rules=["grand_total", "grand_total"]),
            flags=["duplicate", "new_vendor"]),
        rec(3, status="needs_review", created="2026-12-23T11:00:00+00:00", vendor=None,
            date=None, total=50, violations=["subtotal_sum"]),
        rec(4, status="reviewed", vendor="B", date="2026-11-30", total=700, log=[edit]),
        rec(5, status="rejected", vendor="C", total=9999),
        rec(6, status="pending_approval", created="2026-12-22T12:00:00+00:00", total=None),
    ]
    s = stats.compute(records, now=NOW)
    assert s.total == 6
    assert s.by_status["needs_review"] == 2 and s.by_status["rejected"] == 1
    assert s.straight_through_rate == round(1 / 6, 4)
    assert (s.review_queue.size, s.review_queue.oldest_age_hours) == (2, 6.0)
    assert (s.approval_queue.size, s.approval_queue.oldest_age_hours) == (1, 24.0)
    assert s.cost.records == 2 and s.cost.mean_calls == 2.0
    assert s.cost.mean_prompt_tokens == 200 and s.cost.mean_latency_s == 4.0
    # extraction violations where stored, else the current ones
    assert s.violations_by_rule == {"grand_total": 2, "subtotal_sum": 1}
    assert s.business_flags == {"new_vendor": 2, "duplicate": 1}
    assert s.corrections_by_field == {"total_amount": 1, "vendor_name": 1}
    # rejected and total-less records are left out; vendors sorted by spend
    assert [(r.key, r.total, r.count) for r in s.spend_by_vendor] == [
        ("B", 1000, 2), ("A", 100, 1), ("(unknown)", 50, 1)]
    assert [(r.key, r.total) for r in s.spend_by_month] == [
        ("(unknown)", 50), ("2026-11", 700), ("2026-12", 400)]


def test_stats_endpoint(tmp_path):
    store = RecordStore(tmp_path / "r.db")
    store.insert(InvoiceData(vendor_name="A", total_amount=10), "needs_review")
    api.app.dependency_overrides[api.get_store] = lambda: store
    try:
        body = TestClient(api.app).get("/stats").json()
    finally:
        api.app.dependency_overrides.clear()
    assert body["total"] == 1 and body["review_queue"]["size"] == 1
    assert body["spend_by_vendor"] == [{"key": "A", "total": 10, "count": 1}]
    assert body["currency_note"]
