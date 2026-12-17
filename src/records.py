"""Records sink: a small SQLite store for extracted invoices and their review status.

One row per invoice. Scalar invoice fields are columns (so the CSV export is flat); line items,
rule violations and the full extraction result are JSON columns. Validation metadata is always
recomputed from the stored record with src.validator, so a human edit re-checks the rules.
"""

import csv
import io
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from src.schema import SCALAR_FIELDS, InvoiceData, RuleViolation
from src.validator import confidence_score, is_valid, validate

Status = Literal["auto_approved", "needs_review", "reviewed"]
STATUSES: tuple[str, ...] = ("auto_approved", "needs_review", "reviewed")

_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    status TEXT NOT NULL,
    source TEXT,
    note TEXT,
    is_valid INTEGER NOT NULL,
    confidence_score REAL NOT NULL,
    {", ".join(f"{f} {'TEXT' if f in ('vendor_name', 'invoice_number', 'invoice_date') else 'REAL'}"
               for f in SCALAR_FIELDS)},
    line_items TEXT NOT NULL,
    violations TEXT NOT NULL,
    extraction TEXT
)
"""

# CSV columns, in order: one row per invoice, nested values as JSON text.
CSV_COLUMNS: tuple[str, ...] = (
    "id", "created_at", "updated_at", "status", "source", "note", "is_valid",
    "confidence_score", *SCALAR_FIELDS, "line_items", "violations",
)


class StoredRecord(BaseModel):
    id: int
    created_at: str
    updated_at: str
    status: Status
    source: str | None = None
    note: str | None = None
    is_valid: bool
    confidence_score: float
    record: InvoiceData
    violations: list[RuleViolation]
    extraction: dict[str, Any] | None = None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _row_values(record: InvoiceData) -> dict[str, Any]:
    """Columns derived from the invoice record: its fields plus freshly computed validation."""
    violations = validate(record)
    return {
        **{f: getattr(record, f) for f in SCALAR_FIELDS},
        "line_items": json.dumps(
            [it.model_dump() for it in record.line_items], ensure_ascii=False
        ),
        "violations": json.dumps([v.model_dump() for v in violations], ensure_ascii=False),
        "is_valid": int(is_valid(violations)),
        "confidence_score": confidence_score(violations),
    }


class RecordStore:
    """SQLite-backed store. A connection is opened per operation, so it is safe to share one
    store between FastAPI's worker threads."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            db.execute(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    # -- writes

    def insert(
        self,
        record: InvoiceData,
        status: Status,
        source: str | None = None,
        note: str | None = None,
        extraction: dict[str, Any] | None = None,
    ) -> StoredRecord:
        now = _now()
        values = {
            "created_at": now,
            "updated_at": now,
            "status": status,
            "source": source,
            "note": note,
            **_row_values(record),
            "extraction": json.dumps(extraction, ensure_ascii=False) if extraction else None,
        }
        cols = ", ".join(values)
        marks = ", ".join(f":{k}" for k in values)
        with closing(self._connect()) as db, db:
            cur = db.execute(f"INSERT INTO records ({cols}) VALUES ({marks})", values)
            new_id = cur.lastrowid
        return self.get(new_id)

    def update(
        self,
        record_id: int,
        *,
        status: Status | None = None,
        note: str | None = None,
        fields: dict[str, Any] | None = None,
    ) -> StoredRecord | None:
        """Change status/note and/or replace invoice fields (re-validated). None if not found.

        `fields` is a partial InvoiceData (e.g. {"total_amount": 120000}); an unknown name or an
        invalid value raises ValueError (pydantic's ValidationError is one).
        """
        current = self.get(record_id)
        if current is None:
            return None
        values: dict[str, Any] = {"updated_at": _now()}
        if status is not None:
            values["status"] = status
        if note is not None:
            values["note"] = note
        if fields:
            unknown = set(fields) - set(InvoiceData.model_fields)
            if unknown:
                raise ValueError(f"Unknown invoice field(s): {', '.join(sorted(unknown))}")
            merged = InvoiceData.model_validate({**current.record.model_dump(), **fields})
            values.update(_row_values(merged))
        sets = ", ".join(f"{k} = :{k}" for k in values)
        with closing(self._connect()) as db, db:
            db.execute(f"UPDATE records SET {sets} WHERE id = :id", {**values, "id": record_id})
        return self.get(record_id)

    # -- reads

    def _from_row(self, row: sqlite3.Row) -> StoredRecord:
        record = InvoiceData(
            **{f: row[f] for f in SCALAR_FIELDS}, line_items=json.loads(row["line_items"])
        )
        return StoredRecord(
            id=row["id"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            status=row["status"],
            source=row["source"],
            note=row["note"],
            is_valid=bool(row["is_valid"]),
            confidence_score=row["confidence_score"],
            record=record,
            violations=json.loads(row["violations"]),
            extraction=json.loads(row["extraction"]) if row["extraction"] else None,
        )

    def get(self, record_id: int) -> StoredRecord | None:
        with closing(self._connect()) as db:
            row = db.execute("SELECT * FROM records WHERE id = ?", (record_id,)).fetchone()
        return self._from_row(row) if row else None

    def list(self, status: Status | None = None) -> list[StoredRecord]:
        query, args = "SELECT * FROM records", ()
        if status is not None:
            query, args = query + " WHERE status = ?", (status,)
        with closing(self._connect()) as db:
            rows = db.execute(query + " ORDER BY id", args).fetchall()
        return [self._from_row(r) for r in rows]

    def to_csv(self, status: Status | None = None) -> str:
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(CSV_COLUMNS)
        for rec in self.list(status):
            flat = {
                **rec.model_dump(exclude={"record", "violations", "extraction"}),
                **{f: getattr(rec.record, f) for f in SCALAR_FIELDS},
                "line_items": json.dumps(
                    [it.model_dump() for it in rec.record.line_items], ensure_ascii=False
                ),
                "violations": json.dumps(
                    [v.model_dump() for v in rec.violations], ensure_ascii=False
                ),
            }
            writer.writerow(["" if flat[c] is None else flat[c] for c in CSV_COLUMNS])
        return buf.getvalue()
