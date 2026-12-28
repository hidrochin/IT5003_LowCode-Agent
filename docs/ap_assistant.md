# AP Assistant (Dify Agent app)

A chat assistant for the accounts-payable team. It answers questions about the invoices the
extraction workflow stored ("what is waiting for review?", "tổng chi tiêu theo nhà cung cấp tháng
này?"), and approves or rejects an invoice **after the user confirms**. It is a Dify **Agent**
app (function calling) with one Custom Tool, `invoice-records`, which calls our API:

| Tool | API | Use |
|---|---|---|
| `queue_overview` | `GET /query/queues` | what waits for a reviewer / a manager, and why |
| `search_records` | `GET /query/records` | find invoices by status, vendor, date, amount, flag |
| `record_summary` | `GET /query/records/{id}` | one invoice: fields, problems, flags, history |
| `spend_summary` | `GET /query/spend` | spend by vendor, month or status (`this_month`, `last_month`) |
| `review_record` | `PATCH /records/{id}` | approve or reject one invoice (logged with actor `assistant`) |

The query tools are read-only (`src/routers/query.py`). The tool schema the assistant sees
(`dify/invoice_records_tool.json`) narrows `review_record` to `action` (approve/reject), `actor`
and `note`: the assistant cannot edit invoice fields or set a status directly. The model is the
same local `qwen3.5-9b-24k` (Ollama) the extraction uses; nothing leaves the machine.

## Before you start

The same services as the workflow (see docs/dify_workflow.md): Dify at http://localhost, our API
container (`docker compose up -d invoice-agent`, check `curl localhost:8000/health`), and Ollama
running on the Mac.

## 1. Chat with it (already set up)

On 23–24 Dec the agent installed everything into your workspace: the **Ollama** model provider
plugin with the model `qwen3.5-9b-24k`, the Custom Tool **invoice-records**, and the app.

1. Open http://localhost → **Studio** → click **AP Assistant** (🧑‍💼).
2. The left half shows the app's settings: **Instructions** (the rules it follows), **Tools**
   (the 5 tools above), and the model at the top right (`qwen3.5-9b-24k`).
3. The right half, **Debug and Preview**, is a chat. Click one of the suggested questions, or type
   one, e.g. `What's waiting for review?` → Enter. The first answer can take 20–40 s (the local
   model reads the tools and instructions); later ones are faster.
4. Under each answer, click the small **tool** label (e.g. *Used queue_overview*) to see what the
   assistant sent to the tool and what came back. This is the evidence for the report.
5. Try an action on a record that waits for review (take its id from the previous answer), e.g.
   `Approve record 6` → it shows the record and asks you to confirm → `Yes` → it calls
   `review_record`. Check it with `curl -s localhost:8000/records/6`: the status changed and
   `review_log` has an entry with actor `assistant`.

To use it as an end user: **Publish** (top right) → **Run App** opens a chat page.

There are no records yet unless the workflow has stored some. For demo data:
`uv run python scripts/assistant_eval.py seed` adds 9 made-up invoices (a duplicate, a broken
total, a high amount, one rejected); `uv run python scripts/assistant_eval.py unseed` removes them.

## 2. Set it up from scratch (another machine)

1. **Model provider.** Avatar (top right) → **Settings** → **Model Provider** → find **Ollama**
   in the list → **Install** (from the Dify Marketplace). Then on the Ollama card → **Add Model**:
   - Model Name `qwen3.5-9b-24k`, Model Type LLM;
   - Base URL `http://host.docker.internal:11434` (Ollama on the Mac, seen from Docker);
   - Completion mode `Chat`, Model context size `24576`, Upper bound for max tokens `4096`;
   - **Function call support: Yes** (the agent needs it), Vision support: No → **Save**.
2. **Custom Tool.** Run `uv run python scripts/assistant_eval.py schema` (writes
   `dify/invoice_records_tool.json`). **Tools** (top bar) → **Custom** → **Create Custom Tool** →
   name `invoice-records` → paste the file's content into *Schema* → Authentication **None** →
   **Save**. The list shows the 5 tools.
3. **App.** Studio → **Import DSL file** → `dify/ap_assistant.yml` → **Create**. If Dify asks to
   install the Ollama plugin (the file lists it as a dependency), confirm.
4. **Re-link the tools.** The file refers to the Custom Tool by its id in the original workspace.
   In the app, under **Tools**, remove any tool marked as missing and click **+ Add** →
   `invoice-records` → add all 5 again. The app saves automatically.

## 3. Rerun the evaluation

`eval/assistant_questions.json` holds 13 cases (8 English, 5 Vietnamese, two of them two-turn
approve/reject dialogs). Expected values come from the records API just before the run, so the
same questions work on demo or real data. Each turn checks: the right tool was called (and
`review_record` was **not** called before the user confirmed), the answer contains the right ids,
amounts and names, it is in the question's language, and the record's status afterwards.

1. In the app: **API Access** (left sidebar) → **API Key** (top right) → **Create new Secret key**
   → copy it (`app-...`).
2. Run it:
   ```bash
   # on the demo data (seeded first, removed afterwards)
   DIFY_ASSISTANT_KEY=app-... uv run python scripts/assistant_eval.py run --seed
   # on whatever the workflow has stored (no seed); approvals it makes are undone afterwards
   DIFY_ASSISTANT_KEY=app-... uv run python scripts/assistant_eval.py run
   ```
   One line per case (PASS/FAIL, latency, tools called), then the pass rate. Details (every
   answer and tool call) are in `results/<timestamp>_assistant/summary.json`.
3. Delete the key afterwards if you don't need it (**API Key** → trash icon).

Approvals and rejections the assistant makes during the run are undone (status set back with
actor `assistant-eval`), but they stay in the records' `review_log`.

## Results so far

Final run, 28 Dec 2026, on the 50 simulation records plus the demo seed (`run --seed`): **13/13
passed** (8/8 English, 5/5 Vietnamese), median 10.6 s per case, range 1.6–30.2 s
(`results/20261228-222241_assistant/`). Without the seed, 6 cases are skipped because the simulation
leaves both queues empty; the other 7 passed (`results/20261228-221921_assistant/`). Reading the
answers showed two problems the string checks miss: a `$` sign on totals that are mostly VND, and one
vendor listed twice because the extraction misread an accent.

Dry run, 24 Dec 2026, demo seed, `qwen3.5-9b-24k` local: **13/13 passed** (8/8 English, 5/5
Vietnamese), median 23 s per case (`results/20261224-002004_assistant/`). The first dry run
(same day) also chose every tool correctly but answered 4 of 8 English questions in Vietnamese;
the language rule in the instructions fixed that, and the check is now part of every run.

## Limits

- **Latency:** 2–40 s per answer. Each answer is two model calls (choose a tool, then answer)
  over about 3,000 tokens of instructions, tool descriptions and tool output; it is fast when
  Ollama can reuse the previous prompt and slow when another request (e.g. an extraction) ran in
  between. On this Mac Ollama caps the context at 16,384 tokens whatever is configured.
- **Currencies:** the records have no currency field, so spend totals mix VND, IDR and USD. The
  tool says so and the instructions make the assistant say it too.
- **Checks are string matches:** the evaluation checks ids, amounts and names in the answer and
  the language by common Vietnamese words; it does not judge wording.
- **Workspace-bound DSL:** the Custom Tool id in `dify/ap_assistant.yml` belongs to this
  workspace (step 2.4).
