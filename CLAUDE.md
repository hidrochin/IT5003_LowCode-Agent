# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What this project is

A **Generative-AI internship project**: a **Rule-Guided Self-Correcting Extraction Agent** that
extracts structured data from invoices/receipts (primarily **Vietnamese**), checks it with
deterministic rules, and asks the model to revise only the fields that break a rule. It runs as a
Python **FastAPI** service and is used from the open-source **Dify** low-code platform through a
**Custom Tool (OpenAPI)**, inside an operational workflow (extract → validate → route to a records
sink or to human review).

Assigned topic: *Xây dựng hệ thống Low-code AI Agent Platform hỗ trợ tự động hóa vận hành doanh
nghiệp*. Dify is the low-code platform (reused, never forked); our contribution is the agent and
the workflow.

**The authoritative spec is the fast-track plan — read it before planning work:**
- [Fast-Track Internship Project Plan.tex](Fast-Track%20Internship%20Project%20Plan.tex) (source) /
  `Fast-Track Internship Project Plan.pdf` (rendered)
- [internship_project_plan.tex](internship_project_plan.tex) is the **superseded** original
  proposal; keep it for history, don't follow it.

**Deadline: Fri 15 January 2027.** Phase targets (plan §2):
1 Setup + Dify file round-trip spike — 15–17 Dec · 2 Dataset frozen — 18–22 Dec ·
3 Engine/loop/tests — 23–30 Dec · 4 Evaluation — 31 Dec–5 Jan · 5 Dify workflow — 5–8 Jan ·
6 Report/slides — 8–15 Jan.
**Minimum deliverable:** Phases 1–4 + report, even if the Dify workflow isn't reached.

## Current status (handoff, 17 Dec 2026)

**Done (committed):**
- Core modules: validator, LLM client + cache, prompts v1, agent loop, metrics, and the
  evaluation CLI. 270+ tests pass.
- CORD subset: 30 records, built and checked.
- VN tooling, ready for data: `scripts/vn_dataset.py` and [docs/vn_labeling.md](docs/vn_labeling.md).
- Dify 1.21.0 runs at http://localhost (from `~/Desktop/dify/docker`) and the user has an admin
  account. The stub API container `invoice-agent` is reachable through Dify's SSRF proxy.

**First benchmark:** CORD × 3 runs, qwen3.5-9b-24k, prompt v1, at
`results/20261216-004450_qwen3.5-9b-24k/` (gitignored; rerun with
`uv run python -m eval.evaluate --subset cord`, which takes seconds from the cache).
- **The loop never triggered.** All 90 first passes broke none of the 5 rules.
- Field accuracy 94.0% (1041/1107) for both arms, total_amount 100%, regression 0.
- All 3 runs are identical (temperature 0).
- The remaining errors are rule-invisible:
  - descriptions 84%: the model "corrects" misspellings on the receipt;
  - line-item count 87%: it adds extra zero-price modifier lines, e.g. "-ABURA UDON".
- **Consequence:** CORD can only show "no harm". Any gain has to come from the VN subset.

**Decisions (17 Dec; the team lead delegated all decisions to the user):** prompt v1 is frozen
as is (no modifier-line rule); the planted-error experiment is a secondary result; VN favours
harder, Vietnamese-language invoices; Claude corrects VN pre-labels from the images (public
Google images only) and the user checks them (`vn_dataset.py review` / `approve`).

**Done 17 Dec (uncommitted at time of writing):**
- Real API ([src/api.py](src/api.py), [src/records.py](src/records.py)): `/extract/upload`,
  `/extract` (URL), `/records` (SQLite `data/records/`, gitignored), `/records.csv`,
  `PATCH /records/{id}`. Verified live through Dify's SSRF proxy.
- Dify workflow DSL [dify/invoice_workflow.yml](dify/invoice_workflow.yml) (DSL 0.7.0, HTTP
  Request multipart path), validated and run in Dify's engine; import steps in
  [docs/dify_workflow.md](docs/dify_workflow.md). Supersedes the manual spike.
- `src/agent.py`: loop factored into `correct_record()`; `self_correct` byte-identical (cache hits).
- Planted-error experiment [eval/planted.py](eval/planted.py): CORD, 90 trials, 90/90 repaired,
  0 consistent-but-wrong, 1 collateral (a null unit_price filled), regression 0. Best case
  (clear images, single error). `results/20261217-224130_planted_qwen3.5-9b-24k/`.
- VN: 10 imported (vn_001–010) and Claude-corrected; vn_008/009 are unusable templates (leave
  unapproved). Of 8 usable, 6 are English USD export invoices — remaining ~17 should be
  Vietnamese-language. Search engines block scripted downloads, so the user downloads into
  `data/raw/invoices/`; then copy to `data/local/inbox/` → import → prelabel → correct.
  **The repo is PUBLIC.** All VN data stays under the gitignored `data/local/`.

**Waiting on the user:** import the DSL in Dify and run it in the UI; check/approve vn_001–010;
download ~17–20 more Vietnamese invoices.

**Next for Claude:** VN batch 2 → freeze dataset → full A/B on VN (3 runs) + planted on VN →
then the Gemini run once a key exists (only public data goes to the cloud) → report.

## Core principles

- **Scope discipline.** One model for results (Gemini Flash free tier), one correction loop, one
  frozen dataset, one Dify workflow. No Dify core changes, no plugins, no fine-tuning, no RBAC.
  Stretch work (LLM-reflection ablation, Google Sheets export, second model) only after Phase 6.
- **Validator gates the model.** The LLM is re-prompted only when `validator.py` reports concrete
  violations. Records that pass validation exit immediately (early exit).
- **Consistent ≠ correct.** Passing validation doesn't mean the record is right, and a revision can
  overwrite a correct field to make the arithmetic work. Never claim zero regression; measure it.
- **Expected limitation:** rule-consistent errors (wrong invoice number, wrong-but-valid date,
  wrong vendor) are never flagged, so little gain is expected there. Report it; don't hide it.
  A well-measured negative result is a valid outcome — don't force a "win".
- **One codebase.** All logic lives in `src/`; the eval CLI and the FastAPI service call the same
  functions. No duplicated logic in Dify.

## Tech stack

- **Python 3.12** managed with **`uv`**.
- **Pydantic v2** for the schema; the schema sent to the model holds **invoice fields only** —
  metadata (`is_valid`, `confidence_score`, ...) is computed in code.
- **`openai` SDK against OpenAI-compatible endpoints**, switched purely via `.env`:
  - **Local first (current default):** Ollama `BASE_URL=http://localhost:11434/v1`,
    `MODEL_NAME=qwen3.5-9b-24k`, `REASONING_EFFORT=none`. Smoke test (16 Dec, synthetic VN
    receipt): 6/6 key fields in ~10 s; thinking on was 2–3× slower with no gain.
    Use the `-24k`/`-32k` variants — plain tags load with a 4k context.
  - **Pre-labeling** of ground truth uses a *different* family, `gemma4-12b-32k`, so labels
    don't inherit the evaluated model's mistakes; a human corrects every pre-label.
  - Gemini (final eval/demo, once a key exists):
    `BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/`
  - **The response_format schema must mark every property required** (nullable stays
    nullable). Pydantic leaves defaulted fields out of `required`, and Ollama's constrained
    decoding then lets the model stop early (no vendor, no line items).
  - Model: `gemini-3.8-flash` (checked in Gemini docs 15 Dec 2026; 3.7 Flash is deprecated). Its
    free-tier quota isn't published — confirm with a real key. It defaults to medium thinking;
    use low thinking for extraction to save tokens/latency, and record the setting in results.
- **PyMuPDF** to rasterize PDFs to images before a model call.
- **FastAPI + uvicorn** for `POST /extract` and `POST /records`.
- **Dify** self-hosted via Docker Compose (clone `langgenius/dify` only for its `docker/` folder).

## Repository layout

```
.env                    # MODEL_NAME, BASE_URL, API_KEY — never committed (see .env.example)
docker-compose.yml      # FastAPI service on Dify's Docker network
data/
  images/               # frozen invoice images (55)
  ground_truth.json     # CORD labels (tracked); vn labels are in local/ground_truth_vn.json.
                        #   eval/dataset.py load_ground_truth() combines both
  cache/                # SHA-256 response cache keyed on (image, prompt, model, run_id) — CORD only
  local/                # GITIGNORED, VN only (repo is public): images/, vn_labels/,
                        #   ground_truth_vn.json, cache/
  raw/                  # gitignored: CORD parquet, vn_inbox/, import map, pre-label cache
docs/                   # vn_labeling.md (labeling guide), dify_spike.md (Dify test steps)
scripts/
  build_dataset.py      # CORD-v2 → unified schema mapping + integrity check
  vn_dataset.py         # VN: import → prelabel (local model only) → status → merge
src/
  schema.py             # InvoiceData (model-facing), ExtractionResponse (with metadata)
  prompts.py            # extraction + revision prompts — they are the product; keep diffable
  llm.py                # OpenAI-compatible client, image/PDF encoding, cache, token/latency stats
  validator.py          # 5 deterministic rules, zero tokens
  agent.py              # single_pass() and self_correct() — early exit, ≤2 revisions, guardrail
  api.py                # FastAPI: POST /extract, POST /records
eval/
  normalize.py          # per-field normalization
  metrics.py            # accuracy, critical-field, correction-success, regression, invalid, cost
  evaluate.py           # A/B benchmark CLI, one command
tests/                  # pytest: validator, agent loop (fake LLM), normalization, metrics
```

## Schema and rules

Fields: `vendor_name`, `invoice_number`, `invoice_date` (ISO), `line_items[]`
(`description`, `quantity`, `unit_price`, `amount`), `subtotal`, `discount_amount` (opt, 0),
`service_charge` (opt, 0), `tax_amount`, `total_amount`. Money as numbers (VND has no decimals).

Validator rules (with a tolerance; a rule whose inputs are absent is **skipped, not failed**):
1. Mandatory fields present and `total_amount > 0`.
2. `invoice_date` is ISO `YYYY-MM-DD`.
3. Per line item: `|quantity × unit_price − amount| ≤ tol`.
4. `|Σ line_items.amount − subtotal| ≤ tol`.
5. `|subtotal − discount_amount + service_charge + tax_amount − total_amount| ≤ tol`.

Loop: extract → validate → if 0 errors, exit → else revise **only the flagged fields** (image +
error list), max 2 revisions → accept a revision only if violation count **strictly decreases**;
return the best record seen. Implementation details (`src/agent.py`):
- `self_correct`'s first call is identical to `single_pass`'s, so the A/B arms share it via the cache.
- `merge_flagged` enforces the targeting in code: unflagged fields are never taken from a revision;
  a flagged `line_items` with the same item count copies only numbers (descriptions are kept).
- A revision that nulls a previously-set flagged field is rejected (rules skip missing inputs, so
  nulling would otherwise "fix" a violation).
- The loop stops after a rejected revision: at temperature 0 the same prompt returns the same answer.
`confidence_score = max(0, 1 − 0.25 × remaining_violations)`, minus 0.25 if a mandatory field is
missing. It's a validation signal, not a calibrated probability. Dify routes on
`is_valid and confidence_score >= 0.8`.

## Evaluation contract

- **Dataset (frozen, 55):** 25 Vietnamese (primary; manually labeled, all fields) + 30 CORD-v2
  (Indonesian receipts, CC BY 4.0; 15 easy + 15 hard). **CORD has no vendor, invoice number, or
  date labels** — those are unlabeled there and **excluded from scoring**, not counted wrong.
  On `vn`, a null scalar label means "not printed" and is scored as **must be null** (an
  invented invoice number is wrong). A null line-item field is unlabeled on both subsets.
- **Normalized matching:** money — strip separators/currency, compare numerically
  (`1.250.000 VND` == `1250000`); date — ISO; text — trim, collapse whitespace, case-insensitive,
  keep diacritics; quantity — exact. A difference that normalizes equal is **correct**.
- **Line items:** align by order, score fields per item; report count mismatch separately.
- **Report per subset (`vn`, `cord`) and pooled.** Critical fields (invoice number, date, total)
  are reported on the `vn` subset.
- **Metrics:** overall/per-field accuracy, critical-field accuracy, correction-success rate,
  **regression rate** (first-class), math/format-invalid rate, cost (calls, tokens, latency).
- **3 runs** at temperature 0 with distinct `run_id`s; report mean and note variance.

## Dev commands

```bash
uv sync                                   # install
uv run pytest                             # tests
uv run python -m eval.evaluate            # A/B benchmark (one command)
uv run uvicorn src.api:app --reload       # API locally
tectonic "Fast-Track Internship Project Plan.tex"   # rebuild the plan PDF
```

## Dify integration notes

- Dify passes uploaded files as **URLs on its own file server**; the API must fetch them.
- Dify's **SSRF proxy blocks internal hosts** by default — run the API on Dify's Docker network
  and configure the proxy. Fallback: the workflow **HTTP Request** node with a multipart file body.
- Records sink is our own `POST /records` (CSV/SQLite). Google Sheets is optional.

## Open items (confirm with team lead — don't assume)

- ✅ Team lead signed off on the fast-track plan (title, rule-guided method, dataset) — 16 Dec 2026.
- Acceptance threshold, once baseline numbers exist.
- Data privacy: only public data goes to the cloud API.

## Conventions

- Prompts live in `src/prompts.py` and are version-controlled.
- Everything measurable is reproducible by one command; commit the harness, not just results.
- Never commit `.env` or API keys. Don't send company/real invoices to the cloud without sign-off.
- The GitHub repo is public: never commit VN invoice data or model output about it (`data/local/`).
- Commit only when the user asks.
