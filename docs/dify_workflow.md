# Dify workflow: import, run, publish

The workflow [`dify/invoice_workflow.yml`](../dify/invoice_workflow.yml) is the operational
pipeline: **upload an invoice → self-correcting extraction → rule check → save as
`auto_approved` or route to `needs_review`**.

```
Start (invoice file)
  → Extract invoice      HTTP POST http://invoice-agent:8000/extract/upload  (read timeout 300 s)
  → Parse result         Code: reads is_valid, confidence_score, needs_review, the record
  → Needs review?        IF needs_review is true
      ├─ true  → Save for review     HTTP POST /records  {"status": "needs_review", ...}
      └─ false → Save as approved    HTTP POST /records  {"status": "auto_approved", ...}
  → Saved response       Variable Aggregator (whichever save ran)
  → Read saved record    Code: record id + status
  → End                  status, record_id, needs_review, is_valid, confidence_score,
                         violations, revisions, record
```

`needs_review = not (is_valid and confidence_score >= REVIEW_THRESHOLD)`. The threshold is
decided by the API (env `REVIEW_THRESHOLD`, default 0.8), so changing it never needs a workflow
edit.

## Before you start

1. Dify is running at http://localhost and you are logged in.
2. The API is running next to it. From this repo:
   ```bash
   docker compose up -d --build
   curl localhost:8000/health                       # {"status":"ok"}
   ```
3. Ollama is running on the Mac with `qwen3.5-9b-24k` (or `.env` points at Gemini).
4. Dify's SSRF proxy allows our container: `SSRF_PROXY_ALLOW_PRIVATE_DOMAINS=invoice-agent` in
   `~/Desktop/dify/docker/.env` (already set). To check the path Dify uses:
   ```bash
   docker exec docker-api-1 curl -s -x http://ssrf_proxy:3128 http://invoice-agent:8000/health
   ```

## 0. Quick check: the app is already in Studio

On 17 Dec the agent imported this file into your workspace, published it, and ran it end to end
through Dify's Service API. So you don't need to import anything:

1. Open http://localhost → **Studio** → click the app **Invoice Extraction Agent** (🧾).
2. The editor shows 9 nodes, left to right (see the diagram above). Click any node to see its
   settings.
3. Click **Run** (top right), upload `data/images/cord_001.jpg` → **Start Run**, and wait about
   10–20 s. The expected result is in step 2 below.

Steps 1 and 3 below are the from-scratch path, for another machine or after deleting the app.
The app has no API key yet; step 4 shows how to create one.

## 1. Import the workflow (from scratch)

1. Open http://localhost → **Studio** (top bar).
2. Click **Import DSL file** (in the "Create App" card on the left, under *Create from Blank* /
   *Create from Template*).
3. Drag in `dify/invoice_workflow.yml` from this repo (or click to browse to it) → **Create**.
   The app is named **Invoice Extraction Agent**. If one with that name already exists, delete
   the old one first, or you will have two.
4. The editor opens with 9 nodes from left to right. The file uses DSL version 0.7.0, the version
   Dify 1.21.0 uses, so there should be no version warning. If one appears, click **Confirm**.

Nothing needs to be configured: there is no model, key or plugin inside the workflow. The model
lives in our API.

## 2. Test-run it in the editor

1. Click **Run** (top right; the ▷ "Test Run" button).
2. In **Invoice (image or PDF)**, upload `data/images/cord_001.jpg` → **Start Run**.
3. Wait 10–60 s (the first call to a local model is the slowest; `cord_001.jpg` may come back
   at once because the API caches answers). The run panel shows each node turning green. The
   **Result** tab should look like this (`record_id` counts up with each run):
   ```json
   {"status": "auto_approved", "record_id": 1, "needs_review": false, "is_valid": true,
    "confidence_score": 1.0, "violations": [], "revisions": 0, "record": {...}}
   ```
4. Click the **Tracing** tab to see every node's input and output (useful for the report).
5. Check the stored record from a terminal:
   ```bash
   curl -s localhost:8000/records | python3 -m json.tool | head -30
   curl -s localhost:8000/records.csv          # or open it in a browser to download
   ```

To see the review branch, upload an invoice the model gets wrong (a blurry photo, a long
handwritten bill). It ends with `"status": "needs_review"` and the broken rules in `violations`.

## 3. Publish

The API and the web app only serve the **published** version.

1. Click **Publish** (top right) → **Publish Update** (the first time: **Publish**).
2. To try it as an end-user form: **Publish → Run App** opens a web page with the upload form.

Publish again after every change in the editor.

## 4. Call it from outside (Workflow API)

1. In the workflow, open **API Access** (left sidebar of the app, or Publish → *Access API
   Reference*).
2. Top right: **API Key** → **Create new Secret key** → copy it (it starts with `app-`).
3. Upload the file, then run the workflow with it:
   ```bash
   KEY=app-...                       # your key
   # a) upload: returns {"id": "<file id>", ...}
   curl -s -X POST http://localhost/v1/files/upload \
     -H "Authorization: Bearer $KEY" \
     -F file=@data/images/cord_001.jpg -F user=demo
   # b) run (blocking): put the id from a) into upload_file_id
   curl -s -X POST http://localhost/v1/workflows/run \
     -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
     -d '{"inputs": {"invoice": {"type": "image", "transfer_method": "local_file",
                                 "upload_file_id": "<file id>"}},
          "response_mode": "blocking", "user": "demo"}'
   ```
   The answer has `data.outputs` with the End node's fields. For a PDF use `"type": "document"`.
   A public image URL also works without step a):
   `{"type": "image", "transfer_method": "remote_url", "url": "https://..."}`.

## 5. Human review

Records waiting for review, and the review step itself, are plain API calls (they also appear as
tools if you import the Custom Tool below):

```bash
curl -s 'localhost:8000/records?status=needs_review'
# correct a field and mark reviewed (rules are re-checked on the corrected record)
curl -s -X PATCH localhost:8000/records/2 -H 'Content-Type: application/json' \
  -d '{"fields": {"total_amount": 91000}, "note": "checked against the photo"}'
curl -s 'localhost:8000/records.csv?status=reviewed' -o reviewed.csv
```

The interactive API docs are at http://localhost:8000/docs.

## Timeouts

- The **Extract invoice** node waits up to 300 s (read timeout). A local 9B model takes about
  10–30 s per call and the agent makes at most 3 calls, so this leaves a wide margin. To change
  it: click the node → **Timeout** (bottom of the panel; on some versions under *Advanced* or the
  ⚙ settings) → *Read timeout*.
- Dify caps node timeouts with `HTTP_REQUEST_MAX_READ_TIMEOUT` (default 600 s) in
  `~/Desktop/dify/docker/.env`. Raising it needs `docker compose up -d` in that folder.
- A whole workflow run is capped by `WORKFLOW_MAX_EXECUTION_TIME` (default 3600 s), far above
  one invoice.
- Dify's nginx allows 3600 s per request (`NGINX_PROXY_READ_TIMEOUT`), so a `blocking` Workflow
  API call is fine locally. Behind another proxy with a short timeout, use
  `"response_mode": "streaming"`.

## Limits worth knowing

- The **Parse result** Code node keeps at most 30 line items and 30 violation messages in the
  End output (Dify limits Code-node arrays to 30 items by default). The full record is always
  stored by `/records`, which receives the API's raw response.
- An API error (e.g. HTTP 415 for a file that is not an image/PDF, 502 when the model is down)
  makes **Parse result** fail with the API's message, and the run stops before anything is saved.
  Read it in the run's *Tracing* tab, or in `docker logs invoice-agent`.

## Alternative: Custom Tool (OpenAPI)

The same API can also be imported as a Custom Tool, so its operations become tool nodes (or
tools for an Agent):

1. **Tools** (top bar) → **Custom** → **Create Custom Tool**.
2. Name `invoice-extractor`. Under *Schema*, click **Import from URL**, enter
   `http://invoice-agent:8000/openapi.json` → **Import**.
3. Authentication: **None** → **Save**.
4. The tool list shows: `extract_upload` (file parameter), `extract_invoice` (`file_url`),
   `save_record`, `list_records`, `get_record`, `review_record`, `export_records_csv`, `health`.
   Dify's own parser was run on this schema and reads all 8 operations.
5. In a workflow: **+** → **Tools** → **Custom** → `invoice-extractor` → pick the operation.
   For `extract_invoice`, set `file_url` to the file's URL. A Template node with
   `{{ invoice.url }}` (input `invoice` = Start / invoice) produces it; the API rewrites Dify's
   `http://localhost/files/...` URLs to the internal `http://nginx/files/...`. The tool form sends
   object parameters (`result`, `record`, `fields`) as JSON text, which the API accepts.

The importable workflow uses HTTP Request nodes instead of the Custom Tool because the
multipart upload needs no file URL handling and works the same on every Dify setup.

## How the DSL file was checked

End to end, the same way a user does it (17 Dec 2026):
- imported with the service behind Studio's *Import DSL file* (status `completed`, DSL 0.7.0, no
  warnings), published, and given a Service API key;
- run over real HTTP from the Mac: `POST http://localhost/v1/files/upload`, then
  `POST http://localhost/v1/workflows/run` in blocking mode, through Dify's nginx, its worker and
  the SSRF proxy to `invoice-agent`;
  - `cord_001.jpg`: run succeeded in 10.7 s with all 8 steps green, `auto_approved`,
    confidence 1.0, 1 model call. The stored note had the real workflow run id;
  - a Vietnamese invoice from the local set: run succeeded in 14.1 s, went to `needs_review`
    (rule `subtotal_sum`), 3 model calls (one revision accepted, one rejected). `PATCH` then
    marked it `reviewed`.
- the test rows and the test API key were deleted afterwards.

Earlier checks, against the Dify 1.21.0 code in the running `docker-api-1` container:
- DSL version `0.7.0` = `CURRENT_APP_DSL_VERSION`, so the import status is "completed" with no
  warning;
- each node's data validates against its Dify entity class (StartNodeData, HttpRequestNodeData,
  CodeNodeData, IfElseNodeData, VariableAggregatorNodeData, EndNodeData);
- Dify's graph checker (`services.workflow.graph_check.check_graph`) reports no issues;
- the unmodified graph was run in Dify's graph engine with `cord_001.jpg`: it took the
  auto-approve branch and stored a record. A copy whose extraction result violates a rule took
  the review branch.

Not checked: how the editor draws the nodes, which only the browser shows. If a node looks wrong
after import, open it and compare it with the diagram above.
