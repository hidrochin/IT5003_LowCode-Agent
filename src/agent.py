"""Single-pass extraction and the rule-guided self-correction loop.

The validator gates the model: a revision is requested only for concrete rule violations, only
the flagged fields are taken from it (`merge_flagged`), and it is accepted only if the violation
count strictly decreases without nulling a flagged value. The returned record is the best seen.
"""

import re
from collections.abc import Iterable
from typing import Protocol

from src.llm import ExtractionError
from src.prompts import EXTRACTION_PROMPT, revision_prompt
from src.schema import (
    LINE_ITEM_FIELDS,
    CallStats,
    CorrectionStep,
    ExtractionResponse,
    InvoiceData,
    RuleViolation,
)
from src.validator import confidence_score, is_valid, validate

_ITEM_PATH = re.compile(r"^line_items\[(\d+)\]\.(\w+)$")
_SCALARS = tuple(f for f in InvoiceData.model_fields if f != "line_items")
_ITEM_NUMBERS = ("quantity", "unit_price", "amount")


class Extractor(Protocol):
    """What the agent needs from a client (src.llm.LLMClient, or a fake in tests)."""

    def extract(
        self, prompt: str, images: list[bytes], schema: type[InvoiceData], run_id: int = 0
    ) -> tuple[InvoiceData, CallStats]: ...


# ---------------------------------------------------------------- merging


def merge_flagged(
    original: InvoiceData, revised: InvoiceData, paths: Iterable[str]
) -> InvoiceData:
    """Copy `original`, taking from `revised` only the flagged paths.

    - scalar name: the revised value;
    - `line_items[i].field`: that one field, only if item i exists in both records;
    - `line_items`: the numeric fields of every item if the item count is unchanged
      (descriptions are kept: no rule checks them), the whole revised list only if it differs.
    An item-count change is ignored unless `line_items` itself is flagged. Inputs are not mutated.
    """
    paths = set(paths)
    merged = original.model_copy(deep=True)
    item_paths = set()
    for path in paths - {"line_items"}:
        if path in _SCALARS:
            setattr(merged, path, getattr(revised, path))
        elif (m := _ITEM_PATH.match(path)) and m[2] in LINE_ITEM_FIELDS:
            item_paths.add((int(m[1]), m[2]))
        else:
            raise ValueError(f"Unknown field path: {path!r}")

    if "line_items" in paths:
        if len(revised.line_items) != len(original.line_items):
            merged.line_items = [it.model_copy() for it in revised.line_items]
            return merged
        item_paths |= {(i, f) for i in range(len(original.line_items)) for f in _ITEM_NUMBERS}
    for i, field in item_paths:
        if i < len(original.line_items) and i < len(revised.line_items):
            setattr(merged.line_items[i], field, getattr(revised.line_items[i], field))
    return merged


def changed_fields(before: InvoiceData, after: InvoiceData) -> list[str]:
    """Paths whose value differs; an item list whose count changed is reported as `line_items`."""
    out = [f for f in _SCALARS if getattr(before, f) != getattr(after, f)]
    if len(before.line_items) != len(after.line_items):
        out.append("line_items")
    else:
        out += [
            f"line_items[{i}].{f}"
            for i, (a, b) in enumerate(zip(before.line_items, after.line_items))
            for f in LINE_ITEM_FIELDS
            if getattr(a, f) != getattr(b, f)
        ]
    return out


def nulled_fields(before: InvoiceData, after: InvoiceData) -> list[str]:
    """Paths that had a value in `before` and are null in `after`; `line_items` if the list
    was emptied. Only flagged paths can differ after a merge, so this needs no path list."""
    out = [f for f in _SCALARS if getattr(before, f) is not None and getattr(after, f) is None]
    if len(before.line_items) != len(after.line_items):
        # A replaced list escapes subtotal_sum if emptied or if any amount goes missing.
        had_amounts = all(it.amount is not None for it in before.line_items)
        lost_amount = any(it.amount is None for it in after.line_items)
        if before.line_items and (not after.line_items or (had_amounts and lost_amount)):
            out.append("line_items")
    else:
        out += [
            f"line_items[{i}].{f}"
            for i, (a, b) in enumerate(zip(before.line_items, after.line_items))
            for f in LINE_ITEM_FIELDS
            if getattr(a, f) is not None and getattr(b, f) is None
        ]
    return out


# ---------------------------------------------------------------- agent


def _response(
    data: InvoiceData,
    violations: list[RuleViolation],
    stats: CallStats,
    log: list[CorrectionStep] | None = None,
) -> ExtractionResponse:
    log = log or []
    return ExtractionResponse(
        data=data,
        is_valid=is_valid(violations),
        confidence_score=confidence_score(violations),
        iterations_used=len(log),
        validation_errors=violations,
        correction_log=log,
        stats=stats,
    )


def single_pass(images: list[bytes], client: Extractor, run_id: int = 0) -> ExtractionResponse:
    """One extraction call, validated. An ExtractionError propagates to the caller."""
    data, stats = client.extract(EXTRACTION_PROMPT, images, InvoiceData, run_id)
    return _response(data, validate(data), stats)


def self_correct(
    images: list[bytes], client: Extractor, run_id: int = 0, max_revisions: int = 2
) -> ExtractionResponse:
    """Extract, then revise only flagged fields while the violation count strictly decreases.

    The first call is exactly single_pass's, so both A/B arms share it (and its cache entry).
    `iterations_used` counts revision calls (accepted, rejected or failed); `stats` sums all calls.
    """
    first = single_pass(images, client, run_id)
    return correct_record(first.data, images, client, run_id, max_revisions, stats=first.stats)


def correct_record(
    record: InvoiceData,
    images: list[bytes],
    client: Extractor,
    run_id: int = 0,
    max_revisions: int = 2,
    stats: CallStats | None = None,
) -> ExtractionResponse:
    """The revision loop of self_correct, starting from a given record instead of a model call.

    self_correct runs it on its first extraction; eval/planted.py runs it on a record with a
    planted error. `stats` is the cost already spent (added to the revision calls' cost).
    """
    best, best_violations = record, validate(record)
    stats = CallStats() if stats is None else stats
    log: list[CorrectionStep] = []

    for iteration in range(1, max_revisions + 1):
        if not best_violations:
            break
        prompt = revision_prompt(best, best_violations)
        try:
            revised, call_stats = client.extract(prompt, images, InvoiceData, run_id)
        except ExtractionError as e:
            stats += e.stats
            log.append(
                CorrectionStep(
                    iteration=iteration,
                    violations_before=len(best_violations),
                    violations_after=None,
                    accepted=False,
                )
            )
            break
        stats += call_stats

        flagged = {f for v in best_violations for f in v.fields}
        merged = merge_flagged(best, revised, flagged)
        merged_violations = validate(merged)
        # Rules skip when their inputs are missing, so nulling a flagged value would "fix" it
        # and be rewarded; such a revision is rejected however few violations remain.
        accepted = len(merged_violations) < len(best_violations) and not nulled_fields(
            best, merged
        )
        log.append(
            CorrectionStep(
                iteration=iteration,
                violations_before=len(best_violations),
                violations_after=len(merged_violations),
                accepted=accepted,
                changed_fields=changed_fields(best, merged),
            )
        )
        if not accepted:
            # At temperature 0 the same prompt returns the same answer (the cache literally
            # would), so retrying an unchanged best record only wastes a call.
            break
        best, best_violations = merged, merged_violations

    return _response(best, best_violations, stats, log)
