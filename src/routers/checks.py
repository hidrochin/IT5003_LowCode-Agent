"""Business checks and operational statistics: POST /checks, GET /stats.

`/checks` lets a workflow ask, before storing anything, where an extracted invoice should go:
the same checks and routing that `POST /records` applies (src/business.py).
"""

from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field, field_validator, model_validator

from src import business, stats
from src.deps import StoreDep, json_or_none, review_threshold
from src.schema import ExtractionResponse, InvoiceData

router = APIRouter(tags=["operations"])


class CheckIn(BaseModel):
    """The extraction result (`result`, the JSON returned by /extract) or a bare invoice."""

    result: ExtractionResponse | None = Field(
        None, description="The JSON returned by /extract or /extract/upload"
    )
    record: InvoiceData | None = Field(None, description="An invoice record, if no result")
    record_id: int | None = Field(
        None, description="Id of the stored record being re-checked, so it is not its own duplicate"
    )

    _parse_json = field_validator("result", "record", "record_id", mode="before")(
        lambda v: json_or_none(v)
    )

    @model_validator(mode="after")
    def _one_payload(self):
        if (self.result is None) == (self.record is None):
            raise ValueError("Send exactly one of `result` or `record`")
        return self


class CheckOut(BaseModel):
    flags: list[business.BusinessFlag]
    route: Literal["auto_approved", "needs_review", "pending_approval"] = Field(
        description="Where the invoice goes: the status POST /records would give it"
    )
    needs_review: bool = Field(description="route == needs_review")
    needs_approval: bool = Field(description="A manager must approve it (high amount)")
    messages: list[str] = Field(description="The flags' messages, for a review form")


@router.post(
    "/checks",
    response_model=CheckOut,
    operation_id="check_invoice",
    summary="Run the business checks on an extracted invoice",
    description="Duplicate (same vendor and invoice number as a stored record), high amount "
    "(total at or above APPROVAL_THRESHOLD: manager approval), future date, new or missing "
    "vendor. Returns the flags and the route: needs_review if a rule is broken, confidence is "
    "low or a flag needs review; else pending_approval if a manager must approve; else "
    "auto_approved. Stores nothing.",
)
def check_invoice(body: CheckIn, store: StoreDep) -> CheckOut:
    record = body.result.data if body.result is not None else body.record
    flags = business.check(record, store.list(), exclude_id=body.record_id)
    route = business.route_invoice(record, flags, review_threshold())
    return CheckOut(
        flags=flags,
        route=route,
        needs_review=route == "needs_review",
        needs_approval=business.needs_approval(flags),
        messages=[f.message for f in flags],
    )


@router.get(
    "/stats",
    response_model=stats.Stats,
    operation_id="get_stats",
    summary="Operational statistics of the stored invoices",
    description="Counts by status, straight-through rate, review and approval queues (size, "
    "oldest age), mean model cost per invoice, rule violations and business flags, fields "
    "corrected by reviewers, spend by vendor and by month (mixed currencies).",
)
def get_stats(store: StoreDep) -> stats.Stats:
    return stats.compute(store.list())
