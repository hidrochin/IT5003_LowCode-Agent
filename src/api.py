"""FastAPI service used by Dify: invoice extraction (the self-correcting agent) and a records sink.

The extraction endpoints call `src.agent.self_correct`, the same function the evaluation harness
uses; this module only moves bytes in and JSON out. Two ways to send the invoice:
- `POST /extract/upload`: multipart upload (Dify HTTP Request node, form-data `file`);
- `POST /extract`: a Dify file URL that we fetch (Dify Custom Tool).

Configuration (environment / .env):
- BASE_URL, API_KEY, MODEL_NAME, REASONING_EFFORT: the model endpoint (see src/llm.py).
- REVIEW_THRESHOLD (0.8): a record needs review unless is_valid and confidence >= threshold.
- APPROVAL_THRESHOLD (20000000): a total at or above it needs a manager's approval (src/business.py).
- RECORDS_DB (data/records/records.db): SQLite file of the records sink.
- API_CACHE_DIR (data/records/cache): response cache for API calls; empty disables it. Kept apart
  from the tracked evaluation cache (data/cache) because uploads may be private invoices.
- DIFY_FILES_BASE (http://nginx:80): where Dify file URLs are fetched from (see _rewrite).
- PUBLIC_BASE_URL (http://invoice-agent:8000): the server URL advertised in /openapi.json.
- MAX_UPLOAD_MB (20): larger files are rejected with 413.

Further endpoints live in routers under src/routers/ and are included at the bottom of this file
(business checks and statistics: src/routers/checks.py). Dependencies shared with the routers are
in src/deps.py.
"""

import logging
import os
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import unquote, urlsplit, urlunsplit

import httpx
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field, field_validator, model_validator

from src import business
from src.agent import Extractor, self_correct
from src.deps import (  # noqa: F401  (get_extractor/get_store: re-exported for tests)
    ExtractorDep,
    StoreDep,
    get_extractor,
    get_store,
    json_or_none,
    review_threshold,
)
from src.llm import ExtractionError, images_from_bytes
from src.records import Status, StoredRecord, merged_record
from src.schema import ExtractionResponse, InvoiceData

log = logging.getLogger("uvicorn.error")

DESCRIPTION = """\
Rule-guided self-correcting extraction of invoices and receipts (mainly Vietnamese).

The model extracts the invoice; five deterministic rules check it (mandatory total, ISO date,
line-item math, subtotal, grand total); only fields that break a rule are sent back to the model
for revision (at most 2 rounds). `needs_review` tells a workflow where to route the record:
false means it passed every rule with high confidence.
"""

app = FastAPI(
    title="Self-Correcting Invoice Extractor",
    version="1.0.0",
    description=DESCRIPTION,
    servers=[{"url": os.getenv("PUBLIC_BASE_URL", "http://invoice-agent:8000")}],
)

# Dify builds file URLs from its public FILES_URL (e.g. http://localhost/files/...), which inside
# our container points at ourselves. Rewrite scheme+host to an address reachable on Dify's network.
DIFY_FILES_BASE = os.getenv("DIFY_FILES_BASE", "http://nginx:80")
FETCH_TIMEOUT_S = 30


def max_upload_bytes() -> int:
    return int(float(os.getenv("MAX_UPLOAD_MB", "20")) * 1024 * 1024)


# ---------------------------------------------------------------- models


class FileRef(BaseModel):
    file_url: str = Field(
        description="URL of the invoice image or PDF, e.g. a Dify file URL ({{ invoice.url }})"
    )


class ExtractResult(ExtractionResponse):
    """The agent's ExtractionResponse plus routing fields for a workflow.

    `data` is the extracted invoice, `validation_errors` the rule violations left after
    correction, `correction_log` the revision rounds and `stats` the model cost.
    """

    needs_review: bool = Field(
        description="True unless is_valid and confidence_score >= review_threshold"
    )
    status: Literal["auto_approved", "needs_review"] = Field(
        description="Suggested records status: 'needs_review' if needs_review else 'auto_approved'"
    )
    review_threshold: float
    source: str | None = Field(None, description="File name or URL the invoice came from")


class RecordIn(BaseModel):
    """A record to store: the full extraction result (`result`) or just the invoice (`record`)."""

    status: Status | None = Field(
        None,
        description="auto_approved | needs_review | pending_approval | reviewed | rejected. If "
        "omitted: routed from the result's validation and the business checks, else "
        "needs_review for a bare record.",
    )
    result: ExtractResult | ExtractionResponse | None = Field(
        None, description="The JSON returned by /extract or /extract/upload"
    )
    record: InvoiceData | None = Field(None, description="An invoice record, if no result")
    source: str | None = Field(None, description="Where it came from, e.g. 'dify' or a file name")
    note: str | None = None

    _parse_json = field_validator("status", "result", "record", mode="before")(
        lambda v: json_or_none(v)
    )

    @model_validator(mode="after")
    def _one_payload(self):
        if (self.result is None) == (self.record is None):
            raise ValueError("Send exactly one of `result` or `record`")
        return self


class RecordPatch(BaseModel):
    """A human review step: an action, optional field corrections, who did it and why."""

    action: Literal["approve", "reject", "edit"] | None = Field(
        None,
        description="approve: reviewed, or pending_approval while a manager's approval is still "
        "needed (a pending_approval record approved again becomes reviewed); reject: rejected; "
        "edit: change fields only, keep the status. Default approve, unless `status` is sent.",
    )
    status: Status | None = Field(
        None, description="Set this status directly instead of an action (an override)"
    )
    fields: dict[str, Any] | None = Field(
        None,
        description="Invoice fields to replace, e.g. {\"total_amount\": 120000}; rules and "
        "business checks are re-checked after the change",
    )
    actor: str | None = Field(None, description="Who did it, e.g. a reviewer's name or email")
    note: str | None = None

    _parse_json = field_validator("action", "status", "fields", mode="before")(
        lambda v: json_or_none(v)
    )

    @model_validator(mode="after")
    def _action_or_status(self):
        if self.action is not None and self.status is not None:
            raise ValueError("Send either `action` or `status`, not both")
        return self


# ---------------------------------------------------------------- extraction


async def _run_agent(data: bytes, filename: str, client: Extractor, source: str) -> ExtractResult:
    if len(data) > max_upload_bytes():
        raise HTTPException(413, f"File is larger than {max_upload_bytes() // (1024 * 1024)} MB")
    try:
        images = await run_in_threadpool(images_from_bytes, data, filename)
    except ValueError as e:
        raise HTTPException(415, f"Not a readable image or PDF: {e}") from e

    # Model calls block for seconds; run them off the event loop.
    try:
        resp = await run_in_threadpool(self_correct, images, client)
    except ExtractionError as e:
        raise HTTPException(502, f"Model output could not be parsed: {e}") from e
    except Exception as e:  # connection refused, timeouts, API errors from the model endpoint
        log.exception("model call failed")
        raise HTTPException(502, f"Model call failed: {type(e).__name__}: {e}") from e

    threshold = review_threshold()
    needs_review = not (resp.is_valid and resp.confidence_score >= threshold)
    log.info(
        "extracted %s: valid=%s confidence=%.2f revisions=%d calls=%d",
        source, resp.is_valid, resp.confidence_score, resp.iterations_used, resp.stats.calls,
    )
    return ExtractResult(
        **resp.model_dump(),
        needs_review=needs_review,
        status="needs_review" if needs_review else "auto_approved",
        review_threshold=threshold,
        source=source,
    )


def _rewrite(url: str) -> str:
    base = urlsplit(DIFY_FILES_BASE)
    u = urlsplit(url)
    if u.hostname in {"localhost", "127.0.0.1"} or not u.netloc:
        return urlunsplit((base.scheme, base.netloc, u.path, u.query, ""))
    return url


@app.get("/health", summary="Health check", operation_id="health")
def health() -> dict:
    return {"status": "ok"}


@app.post(
    "/extract/upload",
    response_model=ExtractResult,
    operation_id="extract_upload",
    summary="Extract an invoice from an uploaded image or PDF",
    description="Multipart upload (form-data field `file`; JPEG, PNG, WebP or PDF). Runs the "
    "self-correcting agent and returns the invoice, the remaining rule violations, "
    "`is_valid`, `confidence_score` and `needs_review`. Takes 10-60 s with a local model.",
)
async def extract_upload(
    client: ExtractorDep,
    file: Annotated[UploadFile, File(description="Invoice image or PDF")],
) -> ExtractResult:
    data = await file.read()
    log.info("upload: name=%s type=%s size=%d", file.filename, file.content_type, len(data))
    return await _run_agent(data, file.filename or "", client, source=file.filename)


@app.post(
    "/extract",
    response_model=ExtractResult,
    operation_id="extract_invoice",
    summary="Extract an invoice from a file URL",
    description="Fetches the image or PDF at `file_url` (Dify file URLs on localhost are "
    "rewritten to Dify's internal address), runs the self-correcting agent and returns the "
    "invoice, the remaining rule violations, `is_valid`, `confidence_score` and `needs_review`.",
)
async def extract(ref: FileRef, client: ExtractorDep) -> ExtractResult:
    target = _rewrite(ref.file_url)
    log.info("file_url as sent=%s fetched=%s", ref.file_url, target)
    try:
        async with httpx.AsyncClient(timeout=FETCH_TIMEOUT_S, follow_redirects=True) as http:
            r = await http.get(target)
    except httpx.HTTPError as e:
        raise HTTPException(502, f"Could not fetch {target}: {type(e).__name__}: {e}") from e
    if r.status_code != 200:
        raise HTTPException(502, f"Fetching {target} returned HTTP {r.status_code}")
    filename = unquote(Path(urlsplit(target).path).name)
    return await _run_agent(r.content, filename, client, source=ref.file_url)


# ---------------------------------------------------------------- records


@app.post(
    "/records",
    response_model=StoredRecord,
    status_code=201,
    operation_id="save_record",
    summary="Store an extracted invoice",
    description="Records sink. Send the extraction result as `result` (or a bare invoice as "
    "`record`). Rules and business checks (duplicate, high amount, future date, new vendor) run "
    "on the stored record; without a `status`, a result is routed to auto_approved, "
    "needs_review or pending_approval. Returns the stored record with its `id`.",
)
def create_record(body: RecordIn, store: StoreDep) -> StoredRecord:
    result = body.result
    record = result.data if result is not None else body.record
    flags = business.check(record, store.list())
    if result is not None:
        extraction = result.model_dump()
        # Routed from the stored record's own validation, so the status matches its is_valid
        default_status = business.route_invoice(record, flags, review_threshold())
    else:
        extraction, default_status = None, "needs_review"
    status = body.status or default_status
    source = body.source or (getattr(result, "source", None) if result else None)
    stored = store.insert(
        record, status, source=source, note=body.note, extraction=extraction,
        business_flags=flags,
    )
    log.info("stored record %d status=%s flags=%s", stored.id, stored.status,
             [f.code for f in flags])
    return stored


@app.get(
    "/records",
    response_model=list[StoredRecord],
    operation_id="list_records",
    summary="List stored invoices",
    description="All stored records, oldest first; filter with `?status=needs_review`.",
)
def list_records(store: StoreDep, status: Status | None = None) -> list[StoredRecord]:
    return store.list(status)


@app.get(
    "/records.csv",
    response_class=PlainTextResponse,
    operation_id="export_records_csv",
    summary="Export stored invoices as CSV",
    description="One row per invoice; line_items and violations are JSON columns. UTF-8 with a "
    "byte-order mark, so Excel shows Vietnamese diacritics correctly.",
)
def export_records_csv(
    store: StoreDep, status: Annotated[Status | None, Query()] = None
) -> PlainTextResponse:
    return PlainTextResponse(
        "﻿" + store.to_csv(status),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="records.csv"'},
    )


@app.get(
    "/records/{record_id}",
    response_model=StoredRecord,
    operation_id="get_record",
    summary="Get one stored invoice",
)
def get_record(record_id: int, store: StoreDep) -> StoredRecord:
    rec = store.get(record_id)
    if rec is None:
        raise HTTPException(404, f"Record {record_id} not found")
    return rec


@app.patch(
    "/records/{record_id}",
    response_model=StoredRecord,
    operation_id="review_record",
    summary="Review a stored invoice",
    description="Human review step: `action` approve (default), reject or edit, optional field "
    "corrections, e.g. {\"fields\": {\"total_amount\": 120000}}, and the `actor`. Rules and "
    "business checks are re-checked after a change. Approving a record that needs a manager's "
    "approval (high amount) moves it to pending_approval; approving that makes it reviewed. "
    "Every call is appended to the record's review_log.",
)
def review_record(record_id: int, body: RecordPatch, store: StoreDep) -> StoredRecord:
    current = store.get(record_id)
    if current is None:
        raise HTTPException(404, f"Record {record_id} not found")
    try:
        record = merged_record(current.record, body.fields) if body.fields else current.record
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    flags = (
        business.check(record, store.list(), exclude_id=record_id)
        if body.fields else current.business_flags
    )
    if body.status is not None:
        action, status = "set_status", body.status
    else:
        action = body.action or "approve"
        status = {
            "approve": business.status_after_approve(current.status, flags),
            "reject": "rejected",
            "edit": current.status,
        }[action]
    rec = store.update(
        record_id, status=status, note=body.note, fields=body.fields,
        business_flags=flags if body.fields else None, actor=body.actor, action=action,
    )
    log.info("record %d: %s by %s -> %s", record_id, action, body.actor, rec.status)
    return rec


# ---------------------------------------------------------------- routers

from src.routers import checks  # noqa: E402  (routers import src.deps, not this module)
from src.routers import query  # noqa: E402
from src.routers import dashboard  # noqa: E402

app.include_router(checks.router)
app.include_router(query.router)
app.include_router(dashboard.router)
