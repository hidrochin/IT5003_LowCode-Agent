"""Scoring and aggregate metrics for the single-pass vs self-correction benchmark.

Flow: `score_record` turns one prediction into a `{key: correct}` dict (keys only for labeled
fields); the aggregators turn lists of those dicts into `Ratio`s. Every rate carries its
numerator and denominator because subsets are small (25 / 30 records) and a bare percentage
hides that. A rate over an empty denominator is None, never 0.

Keys: scalar fields use their name (`total_amount`); line-item fields use
`line_items[i].<field>` and are grouped as `line_items.<field>`; `line_items.count` records
whether the item count matches and is reported separately from field accuracy.
"""

import re
import statistics
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TypeVar

from eval.normalize import field_match
from src.schema import (
    CRITICAL_FIELDS,
    LINE_ITEM_FIELDS,
    SCALAR_FIELDS,
    CallStats,
    ExtractionResponse,
    GroundTruthRecord,
    InvoiceData,
    RuleName,
    RuleViolation,
)

Scores = dict[str, bool]
T = TypeVar("T")

COUNT_KEY = "line_items.count"
SUBSETS: tuple[str, ...] = ("all", "vn", "cord")

_ITEM_INDEX_RE = re.compile(r"^line_items\[\d+\]\.")
_ITEM_PATH_RE = re.compile(rf"line_items\[\d+\]\.({'|'.join(LINE_ITEM_FIELDS)})")


@dataclass(frozen=True)
class Ratio:
    """A rate with its counts. `rate` is None when the denominator is 0."""

    numerator: int
    denominator: int

    @property
    def rate(self) -> float | None:
        return self.numerator / self.denominator if self.denominator else None

    def __str__(self) -> str:
        rate = "n/a" if self.rate is None else f"{self.rate:.1%}"
        return f"{self.numerator}/{self.denominator} ({rate})"


@dataclass(frozen=True)
class PairedChange:
    """Baseline vs corrected outcome on the same scored keys.

    correction: of keys wrong in the baseline, how many are right after correction.
    regression: of keys right in the baseline, how many are wrong after correction.
    """

    correction: Ratio
    regression: Ratio


@dataclass(frozen=True)
class CostSummary:
    """Per-record means of `CallStats`; fields are None when there are no records."""

    n: int
    mean_calls: float | None
    mean_prompt_tokens: float | None
    mean_completion_tokens: float | None
    mean_total_tokens: float | None
    mean_latency_s: float | None


@dataclass(frozen=True)
class MeanStd:
    """Mean and sample standard deviation across runs. `std` is None with fewer than 2 runs."""

    mean: float | None
    std: float | None
    n: int


# ---------------------------------------------------------------- per-record scoring


def expected_keys(gt: GroundTruthRecord) -> list[str]:
    """Scored keys for a record, in a stable order. Depends only on the ground truth."""
    unknown = set(gt.labeled_fields) - set(SCALAR_FIELDS) - {"line_items"}
    if unknown:
        raise ValueError(f"{gt.id}: unknown labeled_fields {sorted(unknown)}")
    keys = [f for f in SCALAR_FIELDS if f in gt.labeled_fields]
    if "line_items" in gt.labeled_fields:
        keys += [f"line_items[{i}].{f}" for i, f in _labeled_item_fields(gt)]
        keys.append(COUNT_KEY)
    return keys


def _labeled_item_fields(gt: GroundTruthRecord) -> list[tuple[int, str]]:
    """(index, field) pairs with a label. A null line-item field in the ground truth means the
    document doesn't print it (e.g. CORD unit prices), so it is unlabeled, not "must be null"."""
    return [
        (i, f)
        for i, item in enumerate(gt.label.line_items)
        for f in LINE_ITEM_FIELDS
        if getattr(item, f) is not None
    ]


def score_record(pred: InvoiceData | None, gt: GroundTruthRecord) -> Scores:
    """Score one prediction against its label: `{key: correct}` for labeled fields only.

    Line items are aligned by order: predicted item i is compared with label item i; a
    missing predicted item makes all its fields wrong, extra predicted items only affect
    `line_items.count`. `pred=None` (extraction failed) makes every key wrong.
    """
    keys = expected_keys(gt)
    if pred is None:
        return dict.fromkeys(keys, False)

    scores: Scores = {}
    for f in SCALAR_FIELDS:
        if f in gt.labeled_fields:
            scores[f] = field_match(f, getattr(pred, f), getattr(gt.label, f))
    if "line_items" in gt.labeled_fields:
        for i, f in _labeled_item_fields(gt):
            pred_item = pred.line_items[i] if i < len(pred.line_items) else None
            scores[f"line_items[{i}].{f}"] = pred_item is not None and field_match(
                f, getattr(pred_item, f), getattr(gt.label.line_items[i], f)
            )
        scores[COUNT_KEY] = len(pred.line_items) == len(gt.label.line_items)
    return scores


def field_group(key: str) -> str:
    """Group a key for per-field reporting: `line_items[3].amount` -> `line_items.amount`."""
    return _ITEM_INDEX_RE.sub("line_items.", key)


def _selected(key: str, fields: Collection[str] | None) -> bool:
    """Default selection is every field key except the line-item count."""
    group = field_group(key)
    return group != COUNT_KEY if fields is None else group in fields


# ---------------------------------------------------------------- accuracy


def field_accuracy(scores: Iterable[Scores], fields: Collection[str] | None = None) -> Ratio:
    """Share of scored keys that are correct, pooled over records.

    `fields` restricts to these groups (e.g. `CRITICAL_FIELDS`, `["line_items.amount"]`);
    by default all field keys are counted except `line_items.count`.
    """
    num = den = 0
    for record in scores:
        for key, ok in record.items():
            if _selected(key, fields):
                den += 1
                num += ok
    return Ratio(num, den)


def per_field_accuracy(scores: Iterable[Scores]) -> dict[str, Ratio]:
    """Accuracy per field group, including `line_items.count` as its own entry."""
    counts: dict[str, list[int]] = {}
    for record in scores:
        for key, ok in record.items():
            c = counts.setdefault(field_group(key), [0, 0])
            c[0] += ok
            c[1] += 1
    return {group: Ratio(n, d) for group, (n, d) in counts.items()}


def critical_field_accuracy(scores: Iterable[Scores]) -> Ratio:
    """Accuracy over `CRITICAL_FIELDS`. Report it on the `vn` subset, where all are labeled."""
    return field_accuracy(scores, CRITICAL_FIELDS)


def line_item_count_accuracy(scores: Iterable[Scores]) -> Ratio:
    """Share of records (with labeled line items) whose predicted item count is right."""
    return field_accuracy(scores, [COUNT_KEY])


# ---------------------------------------------------------------- paired baseline vs corrected


def _pairs(
    baseline: Sequence[Scores] | Mapping[str, Scores],
    corrected: Sequence[Scores] | Mapping[str, Scores],
) -> list[tuple[Scores, Scores]]:
    """Align records by id (mappings) or by position (sequences); key sets must match."""
    if isinstance(baseline, Mapping) and isinstance(corrected, Mapping):
        if baseline.keys() != corrected.keys():
            raise ValueError("baseline and corrected cover different record ids")
        pairs = [(baseline[rid], corrected[rid]) for rid in baseline]
    elif not isinstance(baseline, Mapping) and not isinstance(corrected, Mapping):
        if len(baseline) != len(corrected):
            raise ValueError(f"record count differs: {len(baseline)} vs {len(corrected)}")
        pairs = list(zip(baseline, corrected))
    else:
        raise TypeError("pass two sequences or two mappings, not one of each")
    for i, (b, c) in enumerate(pairs):
        if b.keys() != c.keys():
            raise ValueError(f"record {i}: scored keys differ; records are misaligned")
    return pairs


def paired_change(
    baseline: Sequence[Scores] | Mapping[str, Scores],
    corrected: Sequence[Scores] | Mapping[str, Scores],
    fields: Collection[str] | None = None,
) -> PairedChange:
    """Correction-success and regression rates between two runs over the same records.

    Records are aligned by position (two lists) or by record id (two dicts). `fields`
    selects key groups as in `field_accuracy` (default: all except `line_items.count`).
    """
    fixed = wrong = broken = right = 0
    for b, c in _pairs(baseline, corrected):
        for key, b_ok in b.items():
            if not _selected(key, fields):
                continue
            if b_ok:
                right += 1
                broken += not c[key]
            else:
                wrong += 1
                fixed += c[key]
    return PairedChange(correction=Ratio(fixed, wrong), regression=Ratio(broken, right))


def paired_change_by_field(
    baseline: Sequence[Scores] | Mapping[str, Scores],
    corrected: Sequence[Scores] | Mapping[str, Scores],
) -> dict[str, PairedChange]:
    """`paired_change` per field group (including `line_items.count`)."""
    pairs = _pairs(baseline, corrected)
    groups = dict.fromkeys(field_group(k) for b, _ in pairs for k in b)
    b_list = [b for b, _ in pairs]
    c_list = [c for _, c in pairs]
    return {g: paired_change(b_list, c_list, [g]) for g in groups}


def flagged_keys(violations: Iterable[RuleViolation], keys: Collection[str]) -> set[str]:
    """Scored keys implicated by validator violations, among a record's `keys`.

    A scalar name or `line_items[i].field` path maps to the same key; `line_items` maps to
    every `line_items[i].*` key plus `line_items.count`. Paths of unlabeled fields have no key
    and are dropped.
    """
    keys = set(keys)
    out: set[str] = set()
    for v in violations:
        for path in v.fields:
            if path == "line_items":
                out |= {k for k in keys if k.startswith("line_items[") or k == COUNT_KEY}
            elif path in SCALAR_FIELDS or _ITEM_PATH_RE.fullmatch(path):
                out |= {path} & keys
            else:
                raise ValueError(f"unknown violation path: {path!r}")
    return out


def restrict(scores: Scores, keys: Collection[str]) -> Scores:
    """`scores` limited to `keys`, e.g. to the flagged keys before `paired_change`."""
    return {k: ok for k, ok in scores.items() if k in keys}


# ---------------------------------------------------------------- validity and cost


def invalid_rate(
    responses: Iterable[ExtractionResponse | None],
    rules: Collection[RuleName] | None = None,
) -> Ratio:
    """Share of records whose final output has >= 1 validation error.

    `rules` restricts which violations count (e.g. `["line_item_math", "subtotal_sum",
    "grand_total"]` for math-invalid, `["date_format"]` for format-invalid). A None response
    (extraction failed, no record produced) counts as invalid only without `rules`: a parse
    failure broke no particular rule, so it is not math- or format-invalid. It stays in the
    denominator either way; failures are reported separately.
    """
    num = den = 0
    for r in responses:
        den += 1
        if r is None:
            num += rules is None
        elif any(rules is None or v.rule in rules for v in r.validation_errors):
            num += 1
    return Ratio(num, den)


def cost_summary(stats: Iterable[CallStats]) -> CostSummary:
    """Mean model calls, tokens and latency per record."""
    items = list(stats)
    if not items:
        return CostSummary(0, None, None, None, None, None)

    def mean(get: Callable[[CallStats], float]) -> float:
        return statistics.fmean(get(s) for s in items)

    return CostSummary(
        n=len(items),
        mean_calls=mean(lambda s: s.calls),
        mean_prompt_tokens=mean(lambda s: s.prompt_tokens),
        mean_completion_tokens=mean(lambda s: s.completion_tokens),
        mean_total_tokens=mean(lambda s: s.prompt_tokens + s.completion_tokens),
        mean_latency_s=mean(lambda s: s.latency_s),
    )


# ---------------------------------------------------------------- grouping and runs


def by_subset(gts: Sequence[GroundTruthRecord], values: Sequence[T]) -> dict[str, list[T]]:
    """Split `values` (aligned with `gts` by position) into `"all"`, `"vn"` and `"cord"`.

    All three keys are always present, possibly with empty lists.
    """
    if len(gts) != len(values):
        raise ValueError(f"length differs: {len(gts)} records vs {len(values)} values")
    out: dict[str, list[T]] = {s: [] for s in SUBSETS}
    for gt, value in zip(gts, values):
        out["all"].append(value)
        out[gt.subset].append(value)
    return out


def mean_std(values: Iterable[float | Ratio | None]) -> MeanStd:
    """Mean and sample std of one metric across runs. None (and None-rate Ratios) are skipped."""
    xs = [v.rate if isinstance(v, Ratio) else v for v in values]
    xs = [x for x in xs if x is not None]
    if not xs:
        return MeanStd(None, None, 0)
    return MeanStd(
        mean=statistics.fmean(xs),
        std=statistics.stdev(xs) if len(xs) > 1 else None,
        n=len(xs),
    )
