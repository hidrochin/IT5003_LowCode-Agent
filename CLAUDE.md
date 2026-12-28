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

## Current status (handoff, 18 Dec 2026)

**Done (committed):**
- Core modules: validator, LLM client + cache, prompts v1, agent loop, metrics, and the
  evaluation CLI. 333 tests pass (17 Dec).
- CORD subset: 30 records, built and checked.
- VN tooling, ready for data: `scripts/vn_dataset.py` and [docs/vn_labeling.md](docs/vn_labeling.md).
- Dify 1.21.0 runs at http://localhost (from `~/Desktop/dify/docker`) and the user has an admin
  account. The API container `invoice-agent` is reachable through Dify's SSRF proxy.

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

**Done 17 Dec (committed in e075c8a):**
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

**Update, late 17 Dec:** invalid templates deleted (vn_008, vn_009, vn_013; their import-map
entries remain so re-downloads are skipped). VN now 11 usable: vn_001–007, 010, 011, 012, 014.
The user checked vn_001–010; **vn_011/012/014 were approved provisionally by Claude** (user's final
check pending). User's own receipt photos go in `data/local/inbox_own/` (private: never to the
cloud); the user allowed Claude to read them for labeling. Preliminary VN A/B (8 invoices): the
loop triggers (4/8); vn_002 prices per 100 pcs, so rule 3 flags a correct document and the
revision makes two amounts consistent-but-wrong — keep as a case study, don't tune the rule.

**VN results, 11 invoices (17 Dec, qwen3.5-9b-24k, prompt v1; preliminary — dataset not frozen):**
- A/B × 3 runs (`results/20261217-233420_qwen3.5-9b-24k/`; runs identical): invalid 45.5% →
  27.3% (15/33 → 9/33; math 12 → 9, date-format 3 → 0); field accuracy 71.9% → 71.5% (−0.4 pp);
  critical fields 66.7% both. Corrected 3 keys (vn_010 unit_price), regressed 6 (vn_002
  line amounts, per-100 pricing); regression on unflagged fields 0. Loop triggered on 15/33;
  revisions accepted 9, rejected 9 (vn_014: 5 violations, revision rejected). Cost +0.55 calls,
  +1,021 tokens, +5.9 s per record. **Reading:** the loop makes records rule-consistent but barely
  more correct; most VN errors (vendor, number, date, descriptions) are rule-invisible.
- Planted on VN (`results/20261217-234021_planted_qwen3.5-9b-24k/`): only 6 of 11 first passes
  are clean, so 12 trials: repaired 9/12, consistent-but-wrong 1/12 (vn_012 subtotal ×10),
  unresolved 2/12, regression 1/109. Harder than CORD (90/90 repaired).

**Dify, 17 Dec:** the workflow is imported in Studio as **Invoice Extraction Agent**, published,
and was run end to end over Dify's Service API (cord_001 → `auto_approved`, 10.7 s; one VN invoice
→ `needs_review`, then `PATCH` → `reviewed`); see docs/dify_workflow.md. Not yet clicked through
in the browser UI by the user; spike Test B (Custom Tool + file URL) never run in the UI.

**Report (18 Dec, draft skeleton, paused by the user — resume later):** `report/report.tex` +
`report/chapters/*.tex` + `report/refs.bib`, built with `tectonic report/report.tex` (
44 pages, 59 placeholders, builds without errors). All numbers come from `uv run python report/make_tables.py [label=]dir ...`
→ `report/generated/` (tracked, since `results/` is gitignored); the text quotes them with
`\res{key}`, and a missing key renders as an orange `\pending` box. Default inputs are the CORD A/B
and CORD planted dirs; the frozen VN run must be passed instead of the CORD-only A/B dir (label
`qwen`), so `qwen_vn_*` tables fill in. `\finaldrafttrue` in report.tex makes any leftover
placeholder a build error. Report to-dos:
- Ch. 4 VN subset text: the user allowed Claude to read their own receipts too, so the
  "only public web images were shown to Claude" placeholder must be rewritten; VN composition,
  count, hash; VN interpretation, case studies (vn_002 per-100 pricing = consistent-but-wrong;
  aggregate wording only, no values); E2 on VN.
- Ch. 5 Dify: replace the "interactive verification pending" box with the 17 Dec Service-API
  run; screenshots still needed (list in the chapter).
- Remaining build warnings: a few underfull boxes in generated tables / verbatim (cosmetic); an
  unapplied fix was to end generated tabulars with `%` and wrap `\resulttable` in `\par\noindent`.
- bib entries carry `TODO verify` notes (printed) until checked; title-page names are pending.

**Pooled result dirs (CORD + VN, 41 records, all from cache, 18 Dec 00:04):** A/B
`results/20261218-000447_qwen3.5-9b-24k/`, planted `results/20261218-000448_planted_qwen3.5-9b-24k/`.
These are the inputs for the report once VN is frozen (rerun both then):
`uv run python report/make_tables.py qwen=results/<ab_dir> qwenpl=results/<planted_dir>`.
`report/` is **not committed yet** (the user paused the report on 18 Dec); it is on disk only.

**Waiting on the user (final check):**
1. Labels: review vn_011/012/014 (provisionally approved by Claude) and glance over all VN labels
   — `uv run python scripts/vn_dataset.py review` → open `data/local/review.html`.
2. Dify UI: open **Invoice Extraction Agent** in Studio → Run → upload `data/images/cord_001.jpg`;
   check the 9 nodes draw correctly and the Publish → Run App page works (docs/dify_workflow.md).
3. Decide: Dify's Logs page still holds the vn_002 test run (extracted VN values, local only).
   Delete it before any screenshot/demo of the Logs page, or keep it.
4. Add more Vietnamese invoices (`data/raw/invoices/`) + own receipts (`data/local/inbox_own/`).

**Next for Claude:** VN batch 2 (import → prelabel → Claude-correct → user approves → merge) →
freeze dataset → rerun `uv run python -m eval.evaluate --runs 3` and
`uv run python -m eval.planted --subset all --seed 0` → report tables + resume the report →
Gemini run once a key exists (only public data goes to the cloud; never `inbox_own`).

## Update 23 Dec 2026 (supersedes the "waiting on the user" list above)

- **Dataset FROZEN 23 Dec: 48 records = 18 VN (easy 5, hard 13) + 30 CORD.** All 18 VN labels
  approved by the user. sha256: ground_truth.json 1a814cbe…, local/ground_truth_vn.json
  a875b195… `EXPECTED_VN = 18` in both scripts.
- **FINAL results (frozen set, qwen3.5-9b-24k, prompt v1; report inputs):** A/B
  `results/20261223-233529_qwen3.5-9b-24k/`, planted `results/20261223-233828_planted_qwen3.5-9b-24k/`
  → `uv run python report/make_tables.py qwen=<ab> qwenpl=<planted>` (done 23 Dec). Commit was
  "dirty" (wave work in the tree; extraction code unchanged) — rerun both after committing for a
  clean hash (seconds, all cached). Runs identical. Pooled: invalid 14.6% → 10.4%, field acc
  80.3% → 80.1%, regression 0.3% (6/1724; 0 on unflagged). VN: invalid 38.9% → 27.8% (date-format
  3 → 0), field acc 65.6% → 65.3%, critical 55.6% both, corrected 3 / regressed 6 (vn_002 again),
  +0.44 calls, +761 tokens, +4.4 s. Planted: 115 trials, repaired 97.4% (CORD 90/90, VN 22/25),
  consistent-but-wrong 1, unresolved 2, GT regression 1/1254.
- **VN set = 18, accepted by the user** (not 25; more may come later). Batch 2 imported as
  vn_015–023; vn_021 (lower-res duplicate of vn_014) and vn_023 (189×267 thumbnail) dropped
  (import-map entries kept). vn_015–020, 022 Claude-corrected, all rule-consistent, **awaiting the
  user's approval**. User decided: total = invoice value, not the balance after an advance
  payment (vn_015, vn_022); vn_016 vendor taken from the logo, as the name line is masked (both in docs/vn_labeling.md).
  User approved vn_011/012/014.
- Dify Logs: the vn_002 test run, its node executions and its upload were deleted (DB + storage).
  Records DB `data/records/records.db` is empty.
- Dify UI click-through is deferred to the final run (Claude tests by code until then).
- **Scope extension (user decision, overrides "stretch work only after Phase 6"):** a
  production-PoC layer on top of the frozen extraction — B business checks (duplicate, high
  amount → manager approval, date checks; `src/business.py`, `POST /checks`, `GET /stats`), A
  Dify Human Input review + manager-approval forms, F ops dashboard, D AP-assistant agent in Dify
  (needs Dify's official Ollama model-provider plugin; none installed yet). The extraction,
  prompts, validator and eval stay frozen; the extras never change the benchmark numbers.
  Waves: 1 = B + data model (23–24 Dec) · 2 = A, F, D in parallel (24–28 Dec) · 3 = integration
  (29–30 Dec) · report 31 Dec–10 Jan · final run 11–12 Jan.
- **Wave 1 + 2 done 23–24 Dec (committed, except the Dify workflow DSL — see wave 3A):** `src/business.py`, `src/stats.py`,
  `src/deps.py`, `src/routers/{checks,query,dashboard}.py` (new endpoints: `/checks`, `/stats`,
  `/query/{records,records/{id},spend,queues}`, `/dashboard`); records statuses add
  `pending_approval`/`rejected`, columns `business_flags`/`review_log`. Dify: "Invoice Extraction
  Agent" = 20 nodes with v2 Human Input review + manager forms (pause → `POST /v1/form/human_input/
  <token>` resumes); "AP Assistant" agent-chat app (`dify/ap_assistant.yml`, custom tool
  `invoice-records`, `docs/ap_assistant.md`), Ollama plugin `langgenius/ollama` 1.0.5 installed,
  qwen3.5-9b-24k is the workspace default (Ollama caps context at 16k on this Mac). Assistant
  dry run 13/13 (made-up data). Synthetic sample invoice `dify/samples/` (fictitious, marked SAMPLE).
- **Wave 3 status at end of session 24 Dec (resume here):**
  - Committed (each commit passes tests alone): 277a9de dataset freeze · 16c2e7c business checks
    · c7bbdcd AP Assistant · 8c37f1a dashboard · 4622d10 CLAUDE.md · 6e947eb report draft ·
    074ed6e synthetic samples + ops simulation. Not pushed.
  - **3R done:** report Ch. 4 VN text with final numbers (49 pages, 33 placeholders, 9 of them in
    the empty PoC chapter "5b"). VN composition verified: 7 Vietnamese-language (vn_001, 010,
    012, 016–019), 11 English export invoices. **User decided: the PoC is its own chapter**
    (`report/chapters/05b_poc.tex`, rendered as Ch. 6 "Production Proof of Concept").
    `report/report.pdf` is not tracked.
  - **3B done:** `dify/samples/make_ops_samples.py` (20 fictitious VN VAT invoices "… DEMO",
    marked SAMPLE; labels in `eval/ops_scenarios.json`), `scripts/ops_simulate.py`,
    `docs/ops_simulation.md`. Dry run of 11 invoices covered all 4 paths; already shows escaped
    errors (degraded high-amount scan and a 420 px image auto/manager-approved with wrong fields).
    Full run NOT done yet.
  - **3A done, committed cb4ba67** (430 tests). Workflow = 26 nodes, generated by
    `dify/build_workflow.py` (a test checks the YAML matches). Dify rejects graph cycles, so
    invalid reviewer input opens a second "Fix input" form; invalid twice → ends `needs_review`
    with the errors. Every PATCH is checked (→ `status: error` + `message`). End outputs add
    `record_status`, `message`. Published app verified: forms time out after 3 days. All 9 E2E cases
    passed (auto, manager, review→manager, reject, bad-then-fixed, bad twice, record deleted →
    error, review timeout, manager timeout). **Dify 1.21 bug on this install:** the per-minute
    form-timeout task crashes on a DB query (since 15 Dec), so timeouts never fire by themselves;
    workaround in docs/dify_workflow.md. Dify is clean: 0 API keys, only the 17 Dec run;
    records DB empty.
  - **Next, in order:** (1) move `data/records/cache` aside (e.g. `cache.bak-20261224`) so timings are real ·
    (2) `uv run python scripts/ops_simulate.py run --reset` (~10–15 min; leaves records for the
    dashboard) · (3) assistant eval on that data: `uv run python scripts/assistant_eval.py run`
    (docs/ap_assistant.md) · (4) PoC chapter (Ch. 6) (business checks, review forms, dashboard
    screenshot, assistant, ops-sim numbers incl. escaped errors) · (5) rerun A/B + planted from
    cache, for a clean commit hash in results · (6) user's final UI
    click-through (docs/dify_workflow.md §0–3, docs/ap_assistant.md).
- Installed Dify 1.21 has native nodes: human-input (form fields with defaults from variables,
  action buttons, delivery to the initiator or by email, timeout), trigger-schedule,
  trigger-webhook, agent/agent_v2, MCP tools.

## Update 28 Dec 2026 (supersedes the wave-3 "Next, in order" list above)

- **Decided by the user:** no slides, only the report; it is an **internship report in English**.
  Name, student ID, class and supervisor are in `report/personal.tex` (gitignored: the repo is public;
  `personal.example.tex` is the fallback). Never write them into a tracked file. No Gemini run (cost).
- **HUST format:** SoICT's internship guide asks for form **SICT.QT08.BM02** (assigned work, results,
  self-assessment; uploaded on qldt.hust.edu.vn). It was page i of the report until the user had it removed (28 Dec);
  the old page is in git history (`report/chapters/00_front.tex`). SoICT has no
  long internship template (its LaTeX template is for graduation theses).
- **Report structure:** 00_abstract, 01 introduction, 02 company, 03 work + timeline, 04
  background, 05 design, 06 evaluation, 07 Dify (26-node workflow), 08 PoC, 09 self-assessment, 10
  conclusion, appendix_results, appendix. `make_tables.py` now also reads `_ops` and `_assistant`
  dirs (`DEFAULT_OPS_DIR`, `DEFAULT_ASSISTANT_DIR`). refs.bib is verified.
- **Final result dirs:** A/B `results/20261228-220908_qwen3.5-9b-24k/`, planted
  `results/20261228-220909_planted_qwen3.5-9b-24k/` (clean commit 7e2efd9, numbers unchanged), ops
  `results/20261228-221708_ops/`: 50 invoices, 0 errors, straight-through 82% (41/50), escaped any
  field 38.6% (17/44), critical 3/44, all planned problems caught, 9.9 s per invoice.
- **Assistant evaluation done:** `results/20261228-222241_assistant/` (`run --seed`: simulation records +
  9 temporary demo records): 13/13 (en 8/8, vi 5/5), median 10.6 s. Two problems the string checks miss: "$"
  on mostly-VND totals; one vendor listed twice after a misread accent. Both are in Ch. 8.
- **Report is complete:** `\finaldrafttrue`, 0 placeholders, form screenshots taken from the published web
  app. Optional: a Studio canvas screenshot saved as `report/figures/studio_canvas.png` appears in Ch. 7
  on the next build. Left: the user's check.
- `data/records/cache.bak-20261224` is the old API cache (kept). The records DB holds the 50
  simulation records (for the dashboard and the assistant).
- **Drafted by Claude, for the user to check:** Ch. 9 (self-assessment), Ch. 2.3 (supervision).
- **Second model (user's decision, 28 Dec): `gemma4-12b-32k` compared with qwen** instead of Gemini (paid,
  outside the budget). A/B `results/20261228-232138_gemma4-12b-32k/`, planted
  `results/20261228-232139_planted_gemma4-12b-32k/` (clean commit 73d7e49; both in `DEFAULT_DIRS`). Single-pass field
  accuracy: CORD 89.2% (qwen 94.0%), VN 55.3% (qwen 65.6%). Same finding: the loop lowers invalid records, not errors.
  Planted: CORD 62/63, VN 21/25, 3 consistent-but-wrong. Caveats, stated in Ch. 6: gemma drafted the VN labels, the
  prompt was developed with qwen, planted trials differ per model.
- **Refactor done (28 Dec), results unchanged:** `eval/common.py` (shared by both benchmarks), `scripts/dify.py`
  (Dify client, temporary API keys), `report/tables/` (one module per result type; `make_tables.py` keeps the
  `DEFAULT_*` dirs), `changed_fields` in `src/schema.py`, `one_payload` in `src/deps.py`, ruff
  (`uv run ruff check .`) and `.github/workflows/tests.yml`. 449 tests. Checked live through Dify.
- Commit messages: no attribution lines (the user's global rule).

## Status at the end of the session, 28 Dec 2026 (resume here)

- **Everything planned is built.** Report: 62 pages, builds with no placeholders. 449 tests pass, ruff is clean.
- **Next: the user reads the report on 29 Dec and sends corrections.** Apply them, rebuild with
  `tectonic report/report.tex`, check the changed pages by eye. The PDF is not in the repo; the user sends it directly.
- **Decided by the user on 28 Dec, keep it this way:** no school form page; internship period 25 Sep 2026 to
  15 Jan 2027 (cover, Ch. 1, Ch. 3.2); no "Who did what" section, no "Use of AI Tools" appendix, no AI-assistant
  bullets in Ch. 9. The labeling protocol in Ch. 6 still says that Claude corrected the pre-labels: it is part of the
  method and of a stated threat to validity.
- **Timeline facts:** first proposal 11 Oct (`internship_project_plan.tex`), fast-track plan 15 Dec, first commit
  16 Dec. The dates in Table 3.1 are real; don't move them.
- **Open question for the user:** other work between 25 Sep and 15 Dec to add to Ch. 3 (never invent it), and
  whether Ch. 3.1 ("this project was the whole of the internship work") is right for the full period.
- **Pushed to GitHub on 28 Dec** at the user's request; the first run of `.github/workflows/tests.yml` passed.
  Ask before the next push.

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
  common.py             # shared by evaluate.py and planted.py
tests/                  # pytest: validator, agent loop (fake LLM), normalization, metrics
report/                 # internship report (LaTeX): report.tex, chapters/, refs.bib, make_tables.py,
                        #   generated/ (tables + \res values from results/*/summary.json)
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
uv run python report/make_tables.py       # report tables from results/ (dirs as args)
tectonic report/report.tex                # build the report PDF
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
