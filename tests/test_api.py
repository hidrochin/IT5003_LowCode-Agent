"""Tests for the FastAPI service (src/api.py) and the records sink, with a scripted fake LLM
client and a mocked HTTP transport: no network, no model."""

import csv
import io
import json

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src import api
from src.llm import ExtractionError
from src.records import RecordStore
from src.schema import CallStats, InvoiceData, LineItem

STATS = CallStats(calls=1, prompt_tokens=100, completion_tokens=50, latency_s=2.0)


class FakeClient:
    """Returns (or raises) scripted results in order and records every call."""

    def __init__(self, *results):
        self.results = list(results)
        self.calls = []

    def extract(self, prompt, images, schema, run_id=0):
        self.calls.append((prompt, images, schema, run_id))
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result, STATS


def make_invoice(**overrides) -> InvoiceData:
    """A clean, rule-consistent record; override fields to break specific rules."""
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


def png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (40, 30), "white").save(buf, format="PNG")
    return buf.getvalue()


def pdf_bytes() -> bytes:
    doc = pymupdf.open()
    doc.new_page(width=200, height=300).insert_text((20, 40), "HOA DON 110.000")
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture
def store(tmp_path):
    return RecordStore(tmp_path / "records.db")


@pytest.fixture
def make_client(store, monkeypatch):
    """Returns a factory: make_client(*llm_results) -> (TestClient, FakeClient)."""
    monkeypatch.delenv("REVIEW_THRESHOLD", raising=False)
    monkeypatch.delenv("MAX_UPLOAD_MB", raising=False)

    def factory(*results):
        fake = FakeClient(*results)
        api.app.dependency_overrides[api.get_extractor] = lambda: fake
        api.app.dependency_overrides[api.get_store] = lambda: store
        return TestClient(api.app), fake

    yield factory
    api.app.dependency_overrides.clear()


def upload(client, data=None, name="receipt.png", ctype="image/png"):
    data = png_bytes() if data is None else data
    return client.post("/extract/upload", files={"file": (name, data, ctype)})


# ---------------------------------------------------------------- basics


def test_health(make_client):
    client, _ = make_client()
    assert client.get("/health").json() == {"status": "ok"}


def test_openapi_has_server_and_operation_ids(make_client):
    client, _ = make_client()
    spec = client.get("/openapi.json").json()
    assert spec["servers"][0]["url"]
    ops = {op["operationId"] for path in spec["paths"].values() for op in path.values()}
    assert {"extract_upload", "extract_invoice", "save_record", "list_records",
            "export_records_csv", "review_record"} <= ops


# ---------------------------------------------------------------- upload


def test_upload_clean_invoice_is_auto_approved(make_client):
    client, fake = make_client(make_invoice())
    r = upload(client)
    assert r.status_code == 200
    body = r.json()
    assert body["is_valid"] is True
    assert body["confidence_score"] == 1.0
    assert body["needs_review"] is False
    assert body["status"] == "auto_approved"
    assert body["validation_errors"] == []
    assert body["iterations_used"] == 0
    assert body["data"]["total_amount"] == 110000
    assert body["source"] == "receipt.png"
    assert body["stats"]["calls"] == 1
    assert len(fake.calls) == 1
    # The image reached the agent as a normalized JPEG
    assert fake.calls[0][1][0][:2] == b"\xff\xd8"


def test_upload_runs_the_correction_loop(make_client):
    bad = make_invoice(total_amount=999)
    client, fake = make_client(bad, make_invoice())
    body = upload(client).json()
    assert len(fake.calls) == 2  # first pass + one accepted revision
    assert body["iterations_used"] == 1
    assert body["correction_log"][0]["accepted"] is True
    assert body["data"]["total_amount"] == 110000
    assert body["needs_review"] is False
    assert body["stats"]["calls"] == 2


def test_upload_unresolved_violation_needs_review(make_client):
    bad = make_invoice(total_amount=999)
    client, _ = make_client(bad, bad)  # revision changes nothing -> rejected
    body = upload(client).json()
    assert body["is_valid"] is False
    assert body["confidence_score"] == 0.75
    assert body["needs_review"] is True
    assert body["status"] == "needs_review"
    assert [v["rule"] for v in body["validation_errors"]] == ["grand_total"]


def test_review_threshold_from_env(make_client, monkeypatch):
    monkeypatch.setenv("REVIEW_THRESHOLD", "1.01")
    client, _ = make_client(make_invoice())
    body = upload(client).json()
    assert body["is_valid"] is True
    assert body["needs_review"] is True  # valid, but confidence 1.0 < 1.01
    assert body["review_threshold"] == 1.01


def test_upload_pdf(make_client):
    client, fake = make_client(make_invoice())
    r = upload(client, pdf_bytes(), "invoice.pdf", "application/pdf")
    assert r.status_code == 200
    assert len(fake.calls[0][1]) == 1  # one page -> one image


@pytest.mark.parametrize(
    "data,name,ctype",
    [(b"hello, not an image", "notes.txt", "text/plain"), (b"", "empty.png", "image/png")],
)
def test_upload_bad_file_is_415(make_client, data, name, ctype):
    client, fake = make_client()
    r = upload(client, data, name, ctype)
    assert r.status_code == 415
    assert fake.calls == []


def test_upload_too_large_is_413(make_client, monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_MB", "0.00001")  # ~10 bytes
    client, fake = make_client()
    assert upload(client).status_code == 413
    assert fake.calls == []


def test_upload_missing_file_is_422(make_client):
    client, _ = make_client()
    assert client.post("/extract/upload").status_code == 422


def test_unparseable_model_output_is_502(make_client):
    client, _ = make_client(ExtractionError("bad json", stats=STATS))
    r = upload(client)
    assert r.status_code == 502
    assert "could not be parsed" in r.json()["detail"]


def test_model_connection_error_is_502(make_client):
    client, _ = make_client(ConnectionError("ollama is down"))
    r = upload(client)
    assert r.status_code == 502
    assert "ollama is down" in r.json()["detail"]


# ---------------------------------------------------------------- URL


@pytest.fixture
def mock_http(monkeypatch):
    """Route the API's outgoing httpx calls to a handler; returns the list of requested URLs."""
    seen: list[str] = []
    responses: dict = {}
    real = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        result = responses.get("next", httpx.Response(200, content=png_bytes()))
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(
        api.httpx, "AsyncClient",
        lambda **kw: real(transport=httpx.MockTransport(handler), **kw),
    )
    return seen, responses


def test_url_extract_rewrites_dify_localhost(make_client, mock_http):
    seen, _ = mock_http
    client, _ = make_client(make_invoice())
    url = "http://localhost/files/abc/file-preview?timestamp=1&nonce=x&sign=y"
    r = client.post("/extract", json={"file_url": url})
    assert r.status_code == 200
    assert seen == ["http://nginx/files/abc/file-preview?timestamp=1&nonce=x&sign=y"]
    assert r.json()["source"] == url
    assert r.json()["needs_review"] is False


def test_url_extract_relative_url_and_external_url(make_client, mock_http):
    seen, _ = mock_http
    client, _ = make_client(make_invoice(), make_invoice())
    client.post("/extract", json={"file_url": "/files/abc/file-preview?sign=y"})
    client.post("/extract", json={"file_url": "https://example.com/r.png"})
    assert seen == ["http://nginx/files/abc/file-preview?sign=y", "https://example.com/r.png"]


def test_url_fetch_http_error_is_502(make_client, mock_http):
    _, responses = mock_http
    responses["next"] = httpx.Response(404)
    client, fake = make_client()
    r = client.post("/extract", json={"file_url": "http://localhost/files/x"})
    assert r.status_code == 502
    assert "404" in r.json()["detail"]
    assert fake.calls == []


def test_url_fetch_connection_error_is_502(make_client, mock_http):
    _, responses = mock_http
    responses["next"] = httpx.ConnectError("no route")
    client, _ = make_client()
    r = client.post("/extract", json={"file_url": "http://localhost/files/x"})
    assert r.status_code == 502
    assert "ConnectError" in r.json()["detail"]


def test_url_fetch_non_image_is_415(make_client, mock_http):
    _, responses = mock_http
    responses["next"] = httpx.Response(200, content=b"<html>login</html>")
    client, _ = make_client()
    assert client.post("/extract", json={"file_url": "http://x/y"}).status_code == 415


# ---------------------------------------------------------------- records


def test_records_roundtrip_from_extraction(make_client):
    bad = make_invoice(total_amount=999)
    client, _ = make_client(make_invoice(), bad, bad)
    ok, review = upload(client).json(), upload(client, name="b.png").json()

    r1 = client.post("/records", json={"result": ok, "source": "dify"})
    assert r1.status_code == 201
    rec1 = r1.json()
    assert rec1["id"] == 1
    assert rec1["status"] == "auto_approved"  # taken from result.status
    assert rec1["source"] == "dify"
    assert rec1["is_valid"] is True
    assert rec1["record"]["vendor_name"] == "Quán Cơm Bà Ba"
    assert rec1["extraction"]["stats"]["calls"] == 1

    rec2 = client.post("/records", json={"result": review, "status": "needs_review"}).json()
    assert rec2["id"] == 2
    assert rec2["source"] == "b.png"  # falls back to result.source
    assert rec2["is_valid"] is False
    assert [v["rule"] for v in rec2["violations"]] == ["grand_total"]

    all_recs = client.get("/records").json()
    assert [r["id"] for r in all_recs] == [1, 2]
    pending = client.get("/records", params={"status": "needs_review"}).json()
    assert [r["id"] for r in pending] == [2]
    assert client.get("/records/2").json()["status"] == "needs_review"
    assert client.get("/records/99").status_code == 404


def test_records_bare_record_and_plain_extraction_response(make_client):
    client, _ = make_client()
    rec = client.post("/records", json={"record": make_invoice().model_dump()}).json()
    assert rec["status"] == "needs_review"  # no result -> default is review
    assert rec["extraction"] is None
    # A plain ExtractionResponse (no needs_review/status) gets its status from the threshold.
    # Another invoice number: the same one would be flagged as a duplicate of the first record.
    plain = {"data": make_invoice(invoice_number="HD-002").model_dump(), "is_valid": True,
             "confidence_score": 1.0,
             "iterations_used": 0, "validation_errors": []}
    assert client.post("/records", json={"result": plain}).json()["status"] == "auto_approved"


@pytest.mark.parametrize(
    "payload",
    [
        {"status": "auto_approved"},  # neither result nor record
        {"record": {"total_amount": 1}, "result": {"data": {}, "is_valid": True,
                                                   "confidence_score": 1, "iterations_used": 0,
                                                   "validation_errors": []}},
        {"record": {"total_amount": 1}, "status": "approved"},  # unknown status
    ],
)
def test_records_bad_payload_is_422(make_client, payload):
    client, _ = make_client()
    assert client.post("/records", json=payload).status_code == 422


def test_records_csv_export(make_client):
    client, _ = make_client()
    client.post("/records", json={"record": make_invoice().model_dump(), "status": "auto_approved"})
    client.post("/records", json={"record": make_invoice(total_amount=5).model_dump()})
    r = client.get("/records.csv")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/csv")
    assert r.content.startswith(b"\xef\xbb\xbf")  # BOM: Excel reads it as UTF-8
    rows = list(csv.DictReader(io.StringIO(r.content.decode("utf-8-sig"))))
    assert [row["id"] for row in rows] == ["1", "2"]
    assert rows[0]["vendor_name"] == "Quán Cơm Bà Ba"
    assert rows[0]["invoice_date"] == "2026-12-15"
    assert float(rows[0]["total_amount"]) == 110000
    assert json.loads(rows[0]["line_items"])[0]["description"] == "Cơm tấm"
    assert json.loads(rows[1]["violations"])[0]["rule"] == "grand_total"
    only_review = list(csv.DictReader(io.StringIO(
        client.get("/records.csv", params={"status": "needs_review"}).content.decode("utf-8-sig"))))
    assert [row["id"] for row in only_review] == ["2"]


def test_patch_review_fixes_fields_and_revalidates(make_client):
    client, _ = make_client()
    rid = client.post("/records", json={"record": make_invoice(total_amount=5).model_dump()}).json()["id"]
    r = client.patch(f"/records/{rid}", json={"fields": {"total_amount": 110000}, "note": "fixed"})
    assert r.status_code == 200
    rec = r.json()
    assert rec["status"] == "reviewed"
    assert rec["note"] == "fixed"
    assert rec["record"]["total_amount"] == 110000
    assert rec["record"]["vendor_name"] == "Quán Cơm Bà Ba"  # untouched fields kept
    assert rec["is_valid"] is True and rec["violations"] == []
    assert client.get("/records", params={"status": "reviewed"}).json()[0]["id"] == rid


def test_patch_status_only(make_client):
    client, _ = make_client()
    rid = client.post("/records", json={"record": make_invoice(total_amount=5).model_dump()}).json()["id"]
    rec = client.patch(f"/records/{rid}", json={}).json()
    assert rec["status"] == "reviewed"
    assert rec["is_valid"] is False  # record unchanged, still violates the total rule


def test_patch_errors(make_client):
    client, _ = make_client()
    rid = client.post("/records", json={"record": make_invoice().model_dump()}).json()["id"]
    assert client.patch("/records/99", json={}).status_code == 404
    r = client.patch(f"/records/{rid}", json={"fields": {"colour": "red"}})
    assert r.status_code == 422 and "colour" in r.json()["detail"]
    assert client.patch(f"/records/{rid}", json={"fields": {"total_amount": "abc"}}).status_code == 422
    assert client.patch(f"/records/{rid}", json={"status": "approved"}).status_code == 422


def test_custom_tool_style_json_strings(make_client):
    """Dify's Custom Tool sends object parameters as JSON text and unset ones as ""."""
    client, _ = make_client()
    rec = client.post("/records", json={
        "record": json.dumps(make_invoice(total_amount=5).model_dump()), "result": "",
        "status": "", "source": "dify-tool",
    }).json()
    assert rec["status"] == "needs_review" and rec["record"]["total_amount"] == 5
    fixed = client.patch(f"/records/{rec['id']}", json={"fields": '{"total_amount": 110000}'})
    assert fixed.json()["is_valid"] is True
    assert client.post("/records", json={"record": "{not json"}).status_code == 422
