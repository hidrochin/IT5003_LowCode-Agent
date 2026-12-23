"""Records sink: a small SQLite store for extracted invoices and their review status.

One row per invoice. Scalar invoice fields are columns (so the CSV export is flat); line items,
rule violations, business flags, the review log and the full extraction result are JSON columns.
Validation metadata is always recomputed from the stored record with src.validator, so a human
edit re-checks the rules. Business flags (src.business) need the other records, so the caller
computes them and passes them in.

Statuses: auto_approved (no person needed), needs_review (a reviewer must look),
pending_approval (valid but a manager must sign off), reviewed (approved by a person), rejected.
Every update appends an entry to the record's review log: who, what action, the status change
and the changed fields.
"""

import csv
import io
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.business import BusinessFlag
from src.schema import SCALAR_FIELDS, InvoiceData, RuleViolation
from src.validator import confidence_score, is_valid, validate

Status = Literal["auto_approved", "needs_review", "pending_approval", "reviewed", "rejected"]
STATUSES: tuple[str, ...] = (
    "auto_approved", "needs_review", "pending_approval", "reviewed", "rejected",
)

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
    extraction TEXT,
    business_flags TEXT NOT NULL DEFAULT '[]',
    review_log TEXT NOT NULL DEFAULT '[]'
)
"""

# Columns added after the first version; a database created before them gets them on open.
_ADDED_COLUMNS: dict[str, str] = {
    "business_flags": "TEXT NOT NULL DEFAULT '[]'",
    "review_log": "TEXT NOT NULL DEFAULT '[]'",
}

# CSV columns, in order: one row per invoice, nested values as JSON text.
CSV_COLUMNS: tuple[str, ...] = (
    "id", "created_at", "updated_at", "status", "source", "note", "is_valid",
    "confidence_score", *SCALAR_FIELDS, "line_items", "violations", "business_flags",
)


class ReviewLogEntry(BaseModel):
    at: str
    actor: str | None = None
    action: str = Field(description="approve | reject | edit | set_status")
    from_status: Status
    to_status: Status
    changed: dict[str, list[Any]] = Field(
        default_factory=dict, description="Changed invoice fields: {field: [old, new]}"
    )
    note: str | None = None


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
    business_flags: list[BusinessFlag] = Field(default_factory=list)
    review_log: list[ReviewLogEntry] = Field(default_factory=list)
    extraction: dict[str, Any] | None = None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _flags_json(flags: list[BusinessFlag]) -> str:
    return json.dumps([f.model_dump() for f in flags], ensure_ascii=False)


def merged_record(current: InvoiceData, fields: dict[str, Any]) -> InvoiceData:
    """`current` with `fields` replaced; an unknown name or an invalid value raises ValueError
    (pydantic's ValidationError is one)."""
    unknown = set(fields) - set(InvoiceData.model_fields)
    if unknown:
        raise ValueError(f"Unknown invoice field(s): {', '.join(sorted(unknown))}")
    return InvoiceData.model_validate({**current.model_dump(), **fields})


def field_changes(old: InvoiceData, new: InvoiceData) -> dict[str, list[Any]]:
    """{field: [old, new]} for every invoice field that differs (line_items as whole lists)."""
    a, b = old.model_dump(), new.model_dump()
    return {f: [a[f], b[f]] for f in InvoiceData.model_fields if a[f] != b[f]}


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
            have = {row["name"] for row in db.execute("PRAGMA table_info(records)")}
            for name, decl in _ADDED_COLUMNS.items():
                if name not in have:
                    db.execute(f"ALTER TABLE records ADD COLUMN {name} {decl}")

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
        business_flags: list[BusinessFlag] | None = None,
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
            "business_flags": _flags_json(business_flags or []),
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
        business_flags: list[BusinessFlag] | None = None,
        actor: str | None = None,
        action: str = "edit",
    ) -> StoredRecord | None:
        """Change status/note, replace invoice fields (re-validated) and/or business flags, and
        append a review-log entry with the field changes. None if not found.

        `fields` is a partial InvoiceData (e.g. {"total_amount": 120000}); an unknown name or an
        invalid value raises ValueError (pydantic's ValidationError is one).
        """
        current = self.get(record_id)
        if current is None:
            return None
        now = _now()
        values: dict[str, Any] = {"updated_at": now}
        if status is not None:
            values["status"] = status
        if note is not None:
            values["note"] = note
        changed: dict[str, list[Any]] = {}
        if fields:
            merged = merged_record(current.record, fields)
            changed = field_changes(current.record, merged)
            values.update(_row_values(merged))
        if business_flags is not None:
            values["business_flags"] = _flags_json(business_flags)
        entry = ReviewLogEntry(
            at=now,
            actor=actor,
            action=action,
            from_status=current.status,
            to_status=status or current.status,
            changed=changed,
            note=note,
        )
        values["review_log"] = json.dumps(
            [e.model_dump() for e in [*current.review_log, entry]], ensure_ascii=False
        )
        sets = ", ".join(f"{k} = :{k}" for k in values)
        with closing(self._connect()) as db, db:
            db.execute(f"UPDATE records SET {sets} WHERE id = :id", {**values, "id": record_id})
        return self.get(record_id)

    def delete(self, record_id: int) -> bool:
        """Remove a record (test and demo cleanup); False if it did not exist."""
        with closing(self._connect()) as db, db:
            return db.execute("DELETE FROM records WHERE id = ?", (record_id,)).rowcount > 0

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
            business_flags=json.loads(row["business_flags"]),
            review_log=json.loads(row["review_log"]),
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
                **rec.model_dump(
                    exclude={"record", "violations", "extraction", "business_flags", "review_log"}
                ),
                **{f: getattr(rec.record, f) for f in SCALAR_FIELDS},
                "line_items": json.dumps(
                    [it.model_dump() for it in rec.record.line_items], ensure_ascii=False
                ),
                "violations": json.dumps(
                    [v.model_dump() for v in rec.violations], ensure_ascii=False
                ),
                "business_flags": _flags_json(rec.business_flags),
            }
            writer.writerow(["" if flat[c] is None else flat[c] for c in CSV_COLUMNS])
        return buf.getvalue()
