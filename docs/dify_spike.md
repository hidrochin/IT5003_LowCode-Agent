# Dify file round-trip spike (Phase 1)

Goal: prove a file uploaded in a Dify workflow reaches our API, and find out which of the two
paths works.

> **Update (17 Dec):** the stub is replaced by the real API, and the full workflow is ready to
> import: see [dify_workflow.md](dify_workflow.md). The tests below still work, but each call now
> runs the model (10–60 s) and returns the extraction result instead of a file receipt. The
> multipart path (Test A) was verified by running the workflow in Dify's engine; Test B has not
> been run in the UI yet.

Before you start:
- Dify (1.21.0) is up at http://localhost and you are logged in as admin.
- `docker ps` shows `invoice-agent` running. If it isn't, start it with `docker compose up -d --build`
  from this repo.
- Dify's SSRF proxy allows `invoice-agent`: `SSRF_PROXY_ALLOW_PRIVATE_DOMAINS=invoice-agent` is set
  in `~/Desktop/dify/docker/.env`.

Test image: `data/images/cord_001.jpg`.

## Test A — HTTP Request node, multipart upload (expected to work)

1. **Studio → Create from Blank → Workflow**. Name it `invoice-spike`.
2. Click the **Start** node and add an input field:
   - Field type **Single File**
   - Variable name `invoice`
   - Supported file types: **Image** and **Document**
   - Upload method: **Local upload**
3. Add an **HTTP Request** node after Start:
   - Method `POST`
   - URL `http://invoice-agent:8000/extract/upload`
   - Body **form-data**: one row with key `file`, type **file**, value the variable `Start / invoice`.
4. Add an **End** node. Its output variable `result` = `HTTP Request / body`.
5. Click **Run**, upload `cord_001.jpg` and run it.
6. Check the result. Success is the extraction JSON: `"is_valid"`, `"confidence_score"`,
   `"needs_review"` and the invoice under `"data"`. In the HTTP Request node's settings, raise the
   read timeout to 300 s first (the default may be shorter than a model call).

## Test B — Custom Tool with a file URL (what the plan prefers)

1. **Tools → Custom → Create Custom Tool**:
   - Name `invoice-extractor`
   - Schema: **Import from URL** `http://invoice-agent:8000/openapi.json`
   - Authentication: **None**
   - Save. The tool list should show `extract_invoice` and `extract_upload`.
2. In the same workflow, add a branch from Start that goes Start → **Template** → **Tool** → End:
   - **Template** node: input variable `invoice` = `Start / invoice`. Template: `{{ invoice.url }}`.
   - **Tool** node: Tools → Custom → `invoice-extractor` → `extract_invoice`. Set `file_url` to the
     Template node's `output`.
3. Run it with `cord_001.jpg`.
4. If the Template output is empty, change the template to `{{ invoice }}` and run again. That
   shows every field Dify keeps for the file; copy the output for the next session.

## What to record (for the next session)

- For each test: did it work, and the exact error if it didn't.
- Our API's view of the request: `docker logs invoice-agent --tail 50`. It logs the upload's name
  and size, or the file URL as Dify sent it and the URL we actually fetched.

Decision rule:
- **Test B works:** the Custom Tool becomes the integration.
- **Only Test A works:** the HTTP Request node becomes the integration. The plan already names this
  as the fallback, and either path counts for the topic.
