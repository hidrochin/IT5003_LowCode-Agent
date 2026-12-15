# Rule-Guided Self-Correcting Invoice Extraction Agent

Internship project on the topic *Xây dựng hệ thống Low-code AI Agent Platform hỗ trợ tự động hóa
vận hành doanh nghiệp* ("Building a low-code AI agent platform to automate business operations").

The agent reads an invoice or receipt image (mainly Vietnamese) with a vision LLM. It checks the
result with five deterministic rules and asks the model to revise only the fields that break a
rule. It runs as a FastAPI service, used from the open-source low-code platform
[Dify](https://github.com/langgenius/dify) through a Custom Tool.

The full spec is in `Fast-Track Internship Project Plan.pdf`.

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
[docs/dify_spike.md](docs/dify_spike.md):

```bash
docker compose up -d --build
```

## Layout

| Path | Contents |
|---|---|
| `src/` | schema, prompts, LLM client and cache, validator, agent loop, API |
| `eval/` | normalization, metrics, benchmark CLI |
| `scripts/` | dataset builders: CORD-v2, and the Vietnamese import/pre-label/merge pipeline |
| `data/` | 30 CORD-v2 receipts and their labels, plus the response cache |
| `docs/` | labeling guide, Dify integration steps |

## Dataset and evaluation

- **Dataset:** 30 receipts from CORD-v2 (CC BY 4.0) plus 25 Vietnamese invoices. The Vietnamese
  invoices are kept local and are not in this repo.
- **Metrics:** field accuracy, critical-field accuracy, correction success and **regression
  rate**, invalid rate, and cost (calls, tokens, latency). Results are reported per subset,
  averaged over 3 runs.

## Status

Work in progress; the deadline is 15 Jan 2027.
- **Done:** the core engine, the evaluation harness and the CORD baseline.
- **Next:** the Vietnamese dataset, the Dify workflow and the report.
