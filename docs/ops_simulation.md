# Operations simulation (accounts-payable PoC)

`scripts/ops_simulate.py` runs a realistic batch of invoices through the **published** Dify app
**Invoice Extraction Agent**, the way a client system would, and measures the process: how many
invoices go straight through, where people are needed, what they correct, and how many wrong
records get approved without anyone looking (escaped errors).

## What is real and what is simulated

| Real | Simulated |
|---|---|
| Upload and run over Dify's Service API (streaming) | The reviewer answering the **Review invoice** form |
| Extraction + self-correction (local `qwen3.5-9b-24k`) | The manager answering the **Manager approval** form |
| The 5 rules, the business checks, the routing | |
| The Human Input forms (paused runs, resumed by form submission) | |
| The records DB, its review log, `/stats`, the dashboard | |

The simulated people:
- **Reviewer:** replaces every *labeled* field the extraction got wrong with the ground truth
  (CORD labels only the amounts and line items; the synthetic invoices label every field), then
  clicks **Approve**, or **Reject** when the scenario says so: a re-submitted duplicate, a printed
  arithmetic error (returned to the vendor), a future date. A perfect reviewer, so the numbers
  show the *best case* for the human step.
- **Manager:** approves, unless the record carries a `duplicate` flag.
- Both answer instantly, so the times are machine time only (extraction, Dify, API).

## The batch (50 invoices)

- **30 CORD receipts** (`data/images/cord_*.jpg`, public, CC BY 4.0), with their labels from
  `data/ground_truth.json`.
- **20 synthetic Vietnamese invoices** (`dify/samples/ops/syn_*.jpg`), drawn by
  `dify/samples/make_ops_samples.py` (seeded; labels and scenarios in `eval/ops_scenarios.json`).
  Every one is marked "HÓA ĐƠN MẪU / SAMPLE"; the companies are made up (names end in "DEMO",
  tax codes 01000000xx).

| Kind | Invoices | Expected route |
|---|---|---|
| clean | syn_01–05 | auto-approved |
| high amount (≥ 20M VND) | syn_06, 07, 08 | manager |
| printed line-item error | syn_09 | review → reject (also high amount) |
| printed grand-total error | syn_10 | review → reject |
| re-submitted duplicate (re-photographed / re-scanned) | syn_11 (of 01), syn_12 (of 07) | review → reject |
| future date | syn_13 | review → reject |
| café receipt without an invoice number | syn_14 | auto; the number must stay null |
| degraded scan (blur, noise + skew, 420 px, 4° photo) | syn_15–18 | depends on what the model reads |
| trade discount | syn_19 | auto |
| degraded scan above the threshold | syn_20 | manager |

The order is a fixed shuffle (seed 7); each duplicate comes after its original.
**Vietnamese invoices from `data/local/` are never used**: they are private.

## How to run it

Prerequisites: Dify and `invoice-agent` running, Ollama up, the workflow published
(docs/dify_workflow.md).

```bash
uv run python scripts/ops_simulate.py plan            # the batch in processing order
uv run python scripts/ops_simulate.py run --reset     # the whole batch, from a clean slate
uv run python scripts/ops_simulate.py run --only syn_06 syn_11   # a few invoices
uv run python scripts/ops_simulate.py reset           # remove the simulation's records + runs
```

- No API key is needed: if `DIFY_WORKFLOW_KEY` is unset, the script creates a temporary
  Service API key for the app in Dify's database and deletes it at the end.
- `--reset` (and `reset`) deletes the records the simulation stored earlier (matched on file
  name *and* a note from a simulation run or simulated person) and the simulation's runs in
  Dify's Logs, with their forms and uploaded files. Records and runs from anything else stay.
- The records stay in the DB after a run, so the dashboard (http://localhost:8000/dashboard) and
  the AP Assistant work on them.
- Output: `results/<timestamp>_ops/summary.md` and `summary.json` (every invoice: path, decisions,
  first and final status, flags, fields the reviewer changed, wrong fields before and after,
  model calls and tokens, machine time).
- The full batch takes about 10–15 minutes with the local model.

## What the summary reports

- **Straight-through rate:** auto-approved / all.
- **Routing:** the path each invoice took (auto, review, manager, review → manager) and the final
  status, with machine time per path.
- **Human work:** how many invoices a reviewer opened, how many needed corrections, and which
  fields were corrected (the same numbers as the dashboard's "fields corrected by people").
- **Escaped errors:** records approved *without a review* (auto-approved, or manager-only)
  whose labeled fields are wrong against the ground truth: any field, a critical field
  (invoice number, date, total), an amount. This is "consistent ≠ correct" in production terms:
  the rules pass, nobody looks, the record is still wrong.
- **Duplicates:** re-submitted, flagged, rejected, and false duplicate flags.
- **Cost per invoice:** model calls, tokens and model latency as recorded at extraction.

## Full run, 28 Dec 2026

`results/20261228-221708_ops/`, empty cache, 50 invoices, no errors: straight-through 82% (41/50);
6 reviewed (5 rejected), 3 manager only; both duplicates, the future date and both printed errors
were caught. Of 44 records approved without a review, 17 (38.6%) had a wrong field, 5 a wrong amount,
3 a wrong invoice number or total. The clearest case is syn_15 (blurred): every amount read 1,000
times too small, so the arithmetic holds and it was auto-approved. 9.9 s machine time per invoice.

## Limitations

- The people are simulated and perfect; real reviewers miss things and take minutes, not
  milliseconds. The human-step numbers are an upper bound on quality and a lower bound on time.
- Half the batch is synthetic: clean renders are easier than real photos, and the scenarios
  were chosen to exercise every route. The routing *mix* is designed, not observed.
- CORD labels only amounts and line items, so on CORD only those can count as escaped errors.
- Amounts in different currencies (IDR receipts, VND invoices) are compared to one threshold
  (the schema has no currency field).
- The API caches model answers (`data/records/cache`): an invoice processed before is answered
  from the cache, so its machine time is small. Its recorded calls, tokens and model latency are
  those of the original extraction. For honest machine times, empty that cache before the run.
