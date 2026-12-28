# Rule-Guided Self-Correcting Invoice Extraction Agent

Internship project on the topic *Xây dựng hệ thống Low-code AI Agent Platform hỗ trợ tự động hóa
vận hành doanh nghiệp* ("Building a low-code AI agent platform to automate business operations").

The agent reads an invoice or receipt image (mainly Vietnamese) with a vision LLM. It checks the
result with five deterministic rules and asks the model to revise only the fields that break a
rule. It runs as a FastAPI service, used from the open-source low-code platform
[Dify](https://github.com/langgenius/dify).

A Dify workflow puts the agent into an accounts-payable process: business checks (duplicates, high
amounts, dates), a review form, a manager-approval form, a dashboard and a chat assistant.

## How it works

```
image ─► extract (LLM) ─► validate (5 rules) ─► 0 violations? ─► done
                               ▲                     │ no
                               └── revise flagged fields only (≤ 2 rounds;
                                   kept only if violations strictly decrease)
```

The five rules:
1. `total_amount` is present and greater than 0.
2. The date is ISO `YYYY-MM-DD`.
3. For each line item, `quantity × unit_price = amount`.
4. The line-item amounts add up to `subtotal`.
5. `subtotal − discount + service + tax = total`.

The response includes `is_valid` and a `confidence_score`. Dify uses them to route each record to
storage or to human review.

## Quick start

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/) and an OpenAI-compatible model
endpoint. The default is local [Ollama](https://ollama.com) with `qwen3.5-9b-24k`.

```bash
uv sync
cp .env.example .env            # choose the model endpoint (Ollama or Gemini)
uv run pytest                   # tests (no model needed)
uv run python -m eval.evaluate  # A/B benchmark: single pass vs self-correction
```

To run the API next to Dify (Dify itself is started from its own `docker/` folder), see
[docs/dify_workflow.md](docs/dify_workflow.md):

```bash
docker compose up -d --build    # API on :8000, dashboard at http://localhost:8000/dashboard
```

With Dify running:

```bash
uv run python scripts/ops_simulate.py run --reset   # 50 invoices through the whole workflow
uv run python scripts/assistant_eval.py run --seed  # chat assistant test cases
```

## Layout

| Path | Contents |
|---|---|
| `src/` | schema, prompts, LLM client and cache, validator, agent loop, business checks, API, dashboard |
| `eval/` | normalization, metrics, A/B benchmark, planted-error experiment, code shared by both (`common.py`) |
| `scripts/` | dataset builders, operations simulation, assistant evaluation, shared Dify client |
| `dify/` | workflow and assistant definitions to import into Dify, synthetic sample invoices |
| `data/` | 30 CORD-v2 receipts and their labels, plus the response cache |
| `docs/` | labeling guide, Dify setup, dashboard, assistant, simulation |
| `report/` | internship report (LaTeX); its tables are generated from the result files |
| `tests/` | unit tests, no model needed |

## Dataset

48 documents, frozen on 23 Dec 2026: 30 receipts from
[CORD-v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) (CC BY 4.0) and 18 invoices of
Vietnamese companies. The Vietnamese images, labels and model responses are kept local and are not in
this repo, so a fresh clone can rerun the CORD part of the benchmark but not the Vietnamese part.

## Results

Local `qwen3.5-9b`, three runs at temperature 0:

| | Single pass | With self-correction |
|---|---|---|
| Vietnamese: records that break a rule | 38.9% | 27.8% |
| Vietnamese: field accuracy | 65.6% | 65.3% |
| CORD: field accuracy | 94.0% | 94.0% (the loop never triggered) |

A second open model, `gemma4-12b`, was less accurate (89.2% on CORD, 55.3% on the Vietnamese set,
single pass) but showed the same pattern: fewer broken rules, no gain in accuracy.

- When one arithmetic error is planted on purpose, the loop (with `qwen3.5-9b`) repairs it in 97.4% of 115 trials.
- In a simulation of 50 invoices, 82% passed without a person, but 38.6% of the records approved
  without a review had at least one wrong field.

**In short:** the rules make records consistent, not correct. They decide well what a person should
look at, but passing them is no proof that a record is right.
