# Operations dashboard

`GET /dashboard` on the API (http://localhost:8000/dashboard) is one HTML page for the person who
runs accounts-payable intake. It shows the same numbers as `GET /stats`, computed from the
records sink, plus the 20 most recent records. It reloads every 30 s; `?refresh=0` turns that off
(for screenshots), `?refresh=N` sets another interval. The page follows the browser's light/dark
setting. It is not in `/openapi.json`, so Dify's Custom Tool import does not list it.

## What it shows

| Block | Meaning |
|---|---|
| Invoices processed | records in the sink |
| Straight-through | share of records still `auto_approved` (no person touched them) |
| Review queue / Approval queue | `needs_review` / `pending_approval` records and the age of the oldest |
| Rejected | records a reviewer rejected (e.g. duplicates) |
| Model cost / invoice | mean latency, model calls and tokens from the stored extraction stats |
| Status | records per status |
| Rules broken on extraction | rules the agent could not fix itself (these invoices went to review) |
| Business flags | duplicate, future date (review), high amount (manager), new/missing vendor (info) |
| Fields corrected by people | from the review log: in how many records a person changed each field, i.e. where the model still needs humans |
| Spend by vendor / by month | sum of `total_amount` of non-rejected records. **Mixed currencies**: the schema has no currency field, so VND, IDR and USD totals are added together (a known PoC limitation) |
| Recent activity | last 20 records with status and flags; `#id` links to `/records/{id}` |

With no records it shows an empty state.

## Code

`src/routers/dashboard.py`: `render(records)` is a pure function (server-rendered HTML, no
scripts, no external assets); the route only loads the records. Tests: `tests/test_dashboard.py`.
