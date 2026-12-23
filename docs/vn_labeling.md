# Labeling the Vietnamese invoices (`vn` subset, 25 documents)

## VN data is local-only

**This repository is public**, and some of the invoices are real or company documents. So
everything about them stays on this machine, under `data/local/`, which is gitignored:

```
data/local/
  inbox/                  the files you drop in (originals)
  import_map.json         original filename -> id/sha256 (filenames may be private)
  images/vn_XXX.jpg|pdf   imported copies, metadata removed
  prelabel_cache/         pre-label model responses
  vn_labels/vn_XXX.json   label drafts (you edit these)
  ground_truth_vn.json    merged vn ground truth
  cache/                  evaluation model responses for vn
```

`data/ground_truth.json` (tracked) holds CORD only; the evaluation and `build_dataset.py check`
combine it with `data/local/ground_truth_vn.json`. Never copy vn files outside `data/local/`,
and never `git add -f` them. Back up `data/local/` yourself (it isn't in git), and keep that
backup private too.

## Workflow

```bash
# 1. Drop photos (jpg/png/webp) or PDFs into data/local/inbox/
#    iPhone HEIC is not accepted: export as JPEG first.
uv run python scripts/vn_dataset.py import      # -> data/local/images/vn_XXX.jpg|pdf
uv run python scripts/vn_dataset.py prelabel    # -> data/local/vn_labels/vn_XXX.json (~10-20 s each)
# 2. Open each vn_XXX.json beside its image, fix every field, then set "reviewed": true
uv run python scripts/vn_dataset.py status      # progress + rule violations of your labels
uv run python scripts/vn_dataset.py review      # data/local/review.html: image beside label, notes
uv run python scripts/vn_dataset.py approve vn_001 vn_002   # same as setting "reviewed": true
uv run python scripts/vn_dataset.py merge       # reviewed drafts -> data/local/ground_truth_vn.json
uv run python scripts/build_dataset.py check    # must say OK
```

- `import` skips files it has already imported (same bytes), so you can add invoices in batches.
- `prelabel` never overwrites a draft with `"reviewed": true`; it redoes other drafts only with
  `--force`. Use `--ids vn_003 vn_007` to target specific invoices.
- `merge` can be re-run any time; it rewrites the vn file and never touches the CORD file.
- Optional: add `"tier": "easy"` or `"tier": "hard"` to a draft.

## What to edit

Edit `label`, and `notes` if something is unusual. Leave `id`, `image`, `prelabel_model` alone.
`labeled_fields` lists the fields that are scored; remove one only if it is printed but truly
cannot be read on the image (say why in `notes`). A field that is simply not printed stays in
the list with value `null`.

## Conventions (they match the extraction prompt and the scoring)

**Label what is PRINTED**, not what it should be. If the printed arithmetic is wrong, keep the
printed numbers and write it in `notes` (e.g. "printed subtotal 120000 but items sum to 125000").
`status` lists rule violations to help you catch typos; a violation on a correctly copied
document is fine.

| Field | Rule |
|---|---|
| money (all amounts) | Plain number, no separators or currency: `1.250.000đ` -> `1250000` |
| `invoice_date` | ISO `YYYY-MM-DD`. Printed dates are **day-first**: `03/04/2026` -> `2026-04-03` |
| `vendor_name` | As printed in the header (store / company name), with diacritics; if the name line is blank or masked, the seller's name from the logo or stamp |
| `invoice_number` | As printed (`Số HĐ`, `Số:`, `No.`), keep letters and leading zeros |
| `discount_amount` | Total discount as a **positive** number (`-5.000` -> `5000`); `0` if none |
| `service_charge` | Service fee / other added charge; `0` if none |
| `tax_amount` | VAT / thuế GTGT; `null` if not printed |
| `subtotal` | Printed sum before discount/service/tax (`Cộng tiền hàng`, `Tạm tính`); `null` if not printed |
| `total_amount` | Grand total payable (`Tổng cộng`, `Tổng thanh toán`), **not** cash given (`Tiền khách đưa`) or change (`Tiền thừa`), and **not** a balance due after an advance payment (the invoice value is the total) |

**Leave a field null only if it is not printed; null is scored as must-be-null.** A model that
invents an invoice number on a receipt that prints none is marked wrong, and so is one that
returns null for a value you forgot to fill in. So never leave a printed value null, and never
fill in a value that isn't printed. `merge` lists each invoice's null fields so you can
double-check them.

**Line items**: one entry per printed item, in printed order.
- `description`: copied exactly, with Vietnamese diacritics (`Cà phê sữa đá`, not `Ca phe sua da`).
- `quantity`: as printed; `null` if no quantity is printed.
- `unit_price`: only if a unit price is printed; otherwise `null`. Don't compute it.
- `amount`: the line total as printed.

## Privacy safeguards

- `import` strips all photo metadata (GPS, phone model, timestamps) and the document info and
  XMP metadata of PDFs (author, producer, creation tool).
- `prelabel` refuses to run unless `BASE_URL` points at a local model (Ollama), so images never
  leave this machine during pre-labeling.
- `build_dataset.py check` fails if vn records or images sit outside `data/local/`.
- The evaluation caches model answers about vn invoices in `data/local/cache/`, not the tracked
  `data/cache/`. Results under `results/` are gitignored too, but they contain extracted vn
  values, so don't publish a vn run's `records.jsonl`.
- **Before any cloud evaluation (Gemini), confirm with the team lead which invoices may be sent.**
