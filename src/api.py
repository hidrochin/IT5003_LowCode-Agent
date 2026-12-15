"""FastAPI service used by Dify. SPIKE STUB: proves a file reaches us from a Dify workflow,
either as a multipart upload (HTTP Request node) or as a Dify file URL (Custom Tool).
The real extraction endpoint replaces the body of `extract` in Phase 5."""

import hashlib
import logging
import os
from urllib.parse import urlsplit, urlunsplit

import httpx
from fastapi import FastAPI, HTTPException, Request, UploadFile
from pydantic import BaseModel

log = logging.getLogger("uvicorn.error")

app = FastAPI(
    title="Self-Correcting Invoice Extractor",
    version="0.1.0",
    servers=[{"url": os.getenv("PUBLIC_BASE_URL", "http://invoice-agent:8000")}],
)

# Dify builds file URLs from its public FILES_URL (e.g. http://localhost/files/...), which inside
# our container points at ourselves. Rewrite scheme+host to an address reachable on Dify's network.
DIFY_FILES_BASE = os.getenv("DIFY_FILES_BASE", "http://nginx:80")


class FileRef(BaseModel):
    file_url: str


class FileReceipt(BaseModel):
    received_via: str
    url_as_sent: str | None = None
    url_fetched: str | None = None
    size_bytes: int
    sha256: str
    content_type: str | None


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


def _rewrite(url: str) -> str:
    base = urlsplit(DIFY_FILES_BASE)
    u = urlsplit(url)
    if u.hostname in {"localhost", "127.0.0.1"} or not u.netloc:
        return urlunsplit((base.scheme, base.netloc, u.path, u.query, ""))
    return url


@app.post("/extract/upload", response_model=FileReceipt, operation_id="extract_upload")
async def extract_upload(file: UploadFile) -> FileReceipt:
    """Receive the invoice as a multipart upload (Dify HTTP Request node)."""
    data = await file.read()
    log.info("upload: name=%s type=%s size=%d", file.filename, file.content_type, len(data))
    return FileReceipt(received_via="multipart", size_bytes=len(data),
                       sha256=hashlib.sha256(data).hexdigest(), content_type=file.content_type)


@app.post("/extract", response_model=FileReceipt, operation_id="extract_invoice")
async def extract(ref: FileRef, request: Request) -> FileReceipt:
    """Receive the invoice as a Dify file URL (Custom Tool) and fetch it."""
    target = _rewrite(ref.file_url)
    log.info("file_url as sent=%s fetched=%s headers=%s", ref.file_url, target,
             dict(request.headers))
    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.get(target)
    if r.status_code != 200:
        raise HTTPException(502, f"fetching {target} returned HTTP {r.status_code}")
    return FileReceipt(received_via="file_url", url_as_sent=ref.file_url, url_fetched=target,
                       size_bytes=len(r.content), sha256=hashlib.sha256(r.content).hexdigest(),
                       content_type=r.headers.get("content-type"))
