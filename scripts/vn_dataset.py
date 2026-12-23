"""Build the Vietnamese (`vn`) part of the frozen evaluation set: import, pre-label, review, merge.

The repository is public and some vn invoices are real/company documents, so EVERYTHING vn stays
on this machine under data/local/ (gitignored); see docs/vn_labeling.md and eval/dataset.py.

Usage:
    uv run python scripts/vn_dataset.py import [--inbox data/local/inbox]
    uv run python scripts/vn_dataset.py prelabel [--ids vn_001 ...] [--model gemma4-12b-32k]
                                                 [--force] [--allow-cloud]
    uv run python scripts/vn_dataset.py status
    uv run python scripts/vn_dataset.py review       # -> data/local/review.html
    uv run python scripts/vn_dataset.py approve vn_001 [...]
    uv run python scripts/vn_dataset.py merge

`--data-dir DIR` (before the subcommand, default data/) moves every path, e.g. for tests.
Under <data-dir>/local/:
    inbox/                 the files you drop in (originals)
    import_map.json        original filename -> id/sha256 (filenames may be private)
    images/vn_XXX.jpg|pdf  imported, metadata-free copies
    prelabel_cache/        pre-label model responses
    vn_labels/vn_XXX.json  label drafts
    ground_truth_vn.json   merged vn records (data/ground_truth.json stays CORD-only)

import
    Files in the inbox get ids vn_001, vn_002, ... in sorted filename order; a file whose sha256
    was imported before is skipped. Images (jpg/jpeg/png/webp) are rotated by their EXIF
    orientation, re-encoded from bare pixels (no EXIF/GPS/XMP/ICC metadata survives), capped at
    1600 px on the longest side and saved as vn_XXX.jpg (JPEG q90, like CORD). PDFs are saved as
    vn_XXX.pdf with their document info and XMP metadata removed (src.llm.load_images
    rasterizes them). Anything else (HEIC, ...) is skipped with a message.

prelabel
    Drafts a label for each imported invoice with a LOCAL model of a different family than the
    evaluated one, so labels don't inherit its mistakes. Refuses a non-local BASE_URL unless
    --allow-cloud. A draft with "reviewed": true is never overwritten, other existing drafts
    only with --force.

status
    One line per draft with the validator's violations of the LABEL. Advisory only: they catch
    typos, but a printed document can itself be inconsistent and the label records what is printed.

merge
    Reviewed drafts -> `vn` GroundTruthRecords, sorted by id, written atomically to
    local/ground_truth_vn.json (replacing it). Unreviewed drafts are skipped and listed. Any
    invalid reviewed draft aborts the merge before anything is written.
    Leave a field null only if it is not printed: null is scored as must-be-null, so a model
    that invents e.g. an invoice number is marked wrong. To leave a field unscored on one
    invoice (printed but truly unreadable), remove it from that draft's labeled_fields.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import io
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.dataset import (  # noqa: E402
    DATA_DIR,
    cord_gt_path,
    load_ground_truth,
    local_dir,
    vn_gt_path,
    vn_images_dir,
)
from src.schema import SCALAR_FIELDS, GroundTruth, GroundTruthRecord, InvoiceData  # noqa: E402

EXPECTED_VN = 18  # frozen 23 Dec 2026 (planned 25; user accepted 18)
MAX_SIDE = 1600
JPEG_QUALITY = 90
DEFAULT_PRELABEL_MODEL = "gemma4-12b-32k"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "host.docker.internal"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
ALL_LABELED_FIELDS = [*SCALAR_FIELDS, "line_items"]
VN_ID = re.compile(r"^vn_(\d{3,})$")


@dataclass(frozen=True)
class Paths:
    """Every vn path, derived from the data directory (all under <data>/local/, gitignored)."""

    data: Path

    @classmethod
    def make(cls, data_dir: Path | str | None = None) -> Paths:
        return cls(data=Path(data_dir) if data_dir else DATA_DIR)

    @property
    def local(self) -> Path:
        return local_dir(self.data)

    @property
    def images(self) -> Path:
        return vn_images_dir(self.data)

    @property
    def labels(self) -> Path:
        return self.local / "vn_labels"

    @property
    def gt(self) -> Path:
        return vn_gt_path(self.data)

    @property
    def inbox(self) -> Path:
        return self.local / "inbox"

    @property
    def import_map(self) -> Path:
        return self.local / "import_map.json"

    @property
    def prelabel_cache(self) -> Path:
        return self.local / "prelabel_cache"


# ---------------------------------------------------------------- helpers


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_json(path: Path, obj: object) -> None:
    """Write JSON atomically (temp file + rename), UTF-8, diacritics kept."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _tidy(obj: object) -> object:
    """1250000.0 -> 1250000 so drafts are easy to read and edit by hand."""
    if isinstance(obj, float) and obj.is_integer():
        return int(obj)
    if isinstance(obj, dict):
        return {k: _tidy(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_tidy(v) for v in obj]
    return obj


def _rel(path: Path, base: Path) -> str:
    try:
        return str(path.relative_to(base))
    except ValueError:
        return str(path)


def _imported_images(paths: Paths) -> dict[str, Path]:
    """id -> image file for every vn_XXX.jpg / .pdf in the images folder."""
    out = {}
    if paths.images.is_dir():
        for p in sorted(paths.images.iterdir()):
            if VN_ID.match(p.stem) and p.suffix.lower() in (".jpg", ".pdf"):
                out[p.stem] = p
    return out


def _drafts(paths: Paths) -> list[Path]:
    if not paths.labels.is_dir():
        return []
    return sorted(p for p in paths.labels.glob("vn_*.json") if VN_ID.match(p.stem))


def _load_draft(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- import


def _clean_jpeg(data: bytes) -> bytes:
    """EXIF-rotate, flatten to RGB, cap size, and re-encode from bare pixels (no metadata)."""
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(data)) as src:
        src.load()
        img = ImageOps.exif_transpose(src)
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            rgb = Image.new("RGB", rgba.size, (255, 255, 255))
            rgb.paste(rgba, mask=rgba.getchannel("A"))
        else:
            rgb = img.convert("RGB")
    rgb.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)  # keeps aspect, never enlarges
    bare = Image.new("RGB", rgb.size)  # fresh image: carries no info/exif/icc from the source
    bare.paste(rgb)
    buf = io.BytesIO()
    bare.save(buf, "JPEG", quality=JPEG_QUALITY, optimize=True)
    return buf.getvalue()


def _clean_pdf(data: bytes) -> bytes:
    """Remove the document info (author, producer, dates, ...) and XMP metadata; rewrite the
    file with garbage collection so the old objects are gone, not just unreferenced."""
    import pymupdf

    with pymupdf.open(stream=data, filetype="pdf") as doc:
        if doc.needs_pass:
            raise ValueError("PDF is password-protected")
        if doc.page_count == 0:
            raise ValueError("PDF has no pages")
        doc.set_metadata({})
        doc.del_xml_metadata()
        return doc.tobytes(garbage=4, clean=True, deflate=True)


def cmd_import(paths: Paths, inbox: Path | None = None) -> int:
    inbox = inbox or paths.inbox
    if not inbox.is_dir():
        inbox.mkdir(parents=True, exist_ok=True)
        print(f"Created the inbox {inbox}. Put the invoice photos/PDFs there and run import again.")
        return 0

    mapping = json.loads(paths.import_map.read_text("utf-8")) if paths.import_map.exists() else {}
    entries: list[dict] = mapping.get("files", [])
    by_sha = {e["sha256"]: e for e in entries}
    used = {int(VN_ID.match(e["id"]).group(1)) for e in entries}
    used |= {int(VN_ID.match(i).group(1)) for i in _imported_images(paths)}
    next_n = max(used, default=0) + 1

    files = sorted(p for p in inbox.iterdir() if p.is_file() and not p.name.startswith("."))
    if not files:
        print(f"No files in {inbox}.")
        return 0
    paths.images.mkdir(parents=True, exist_ok=True)
    imported, skipped = [], []
    for src in files:
        data = src.read_bytes()
        sha = _sha256(data)
        if sha in by_sha:
            skipped.append(f"{src.name}: already imported as {by_sha[sha]['id']}")
            continue
        ext = src.suffix.lower()
        try:
            if ext == ".pdf":
                out_bytes, out_ext = _clean_pdf(data), ".pdf"
            elif ext in IMAGE_EXTS:
                out_bytes, out_ext = _clean_jpeg(data), ".jpg"
            else:
                skipped.append(
                    f"{src.name}: unsupported type {ext or '(none)'} - export it as JPEG "
                    "(iPhone: Settings > Camera > Formats > Most Compatible, or share/export "
                    "as JPEG) and drop it in the inbox again"
                )
                continue
        except Exception as e:  # Pillow / PyMuPDF raise several types for bad input
            skipped.append(f"{src.name}: unreadable ({e}) - re-export it as JPEG or PDF")
            continue
        rid = f"vn_{next_n:03d}"
        next_n += 1
        dest = paths.images / f"{rid}{out_ext}"
        dest.write_bytes(out_bytes)
        entry = {
            "source": src.name,
            "sha256": sha,
            "id": rid,
            "image": _rel(dest, paths.data),
            "imported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        entries.append(entry)
        by_sha[sha] = entry
        imported.append(f"{src.name} -> {entry['image']}")
        _write_json(paths.import_map, {"files": entries})  # after each file: crash-safe

    for line in imported:
        print(f"imported  {line}")
    for line in skipped:
        print(f"skipped   {line}")
    total = len(_imported_images(paths))
    print(f"\n{len(imported)} imported, {len(skipped)} skipped; {total} vn image(s) now in "
          f"{paths.images} (target {EXPECTED_VN}).")
    return 0


# ---------------------------------------------------------------- prelabel


def is_local_url(base_url: str) -> bool:
    return (urlparse(base_url).hostname or "").lower() in LOCAL_HOSTS


def make_prelabel_client(model: str, cache_dir: Path):
    from src.llm import LLMClient, LLMConfig

    config = dataclasses.replace(LLMConfig.from_env(), model=model, reasoning_effort="none")
    return LLMClient(config, cache_dir=cache_dir)


def cmd_prelabel(
    paths: Paths,
    ids: list[str] | None = None,
    model: str = DEFAULT_PRELABEL_MODEL,
    force: bool = False,
    allow_cloud: bool = False,
    client=None,
) -> int:
    """`client` is an LLMClient-like object (injectable for tests); built from .env by default."""
    from src.llm import ExtractionError, load_images
    from src.prompts import EXTRACTION_PROMPT

    if client is None:
        client = make_prelabel_client(model, paths.prelabel_cache)
    base_url = client.config.base_url
    if not is_local_url(base_url):
        if not allow_cloud:
            print(
                f"REFUSED: BASE_URL {base_url!r} is not a local model. The vn invoices may be "
                "real/company documents and must stay on this machine. Point BASE_URL at Ollama "
                "(http://localhost:11434/v1), or pass --allow-cloud only for invoices the team "
                "lead has cleared for cloud use."
            )
            return 2
        print(f"WARNING: --allow-cloud: images will be sent to {base_url}")

    available = _imported_images(paths)
    targets = ids or sorted(available)
    unknown = [i for i in targets if i not in available]
    if unknown:
        print(f"Not imported (no images/vn_XXX.jpg|pdf): {', '.join(unknown)}")
        return 1
    if not targets:
        print("Nothing imported yet; run `import` first.")
        return 0

    paths.labels.mkdir(parents=True, exist_ok=True)
    model_name = client.config.model
    todo = []
    for rid in targets:
        draft_path = paths.labels / f"{rid}.json"
        if draft_path.exists():
            try:
                reviewed = _load_draft(draft_path).get("reviewed") is True
            except (OSError, json.JSONDecodeError):
                reviewed = False
            if reviewed:
                print(f"{rid}: reviewed draft, never overwritten - skipped")
                continue
            if not force:
                print(f"{rid}: draft exists - skipped (use --force to redo it)")
                continue
        todo.append(rid)

    print(f"Pre-labeling {len(todo)} invoice(s) with {model_name} at {base_url} "
          "(~10-20 s each)" if todo else "Nothing to pre-label.")
    failed = 0
    for n, rid in enumerate(todo, start=1):
        image = available[rid]
        draft = {
            "id": rid,
            "image": _rel(image, paths.data),
            "reviewed": False,
            "prelabel_model": model_name,
            "notes": "",
            "labeled_fields": list(ALL_LABELED_FIELDS),
            "label": InvoiceData().model_dump(mode="json"),
        }
        try:
            images = load_images(image)
        except ValueError as e:
            print(f"[{n}/{len(todo)}] {rid}: cannot load image: {e} - no draft written")
            failed += 1
            continue
        t0 = time.perf_counter()
        try:
            data, stats = client.extract(EXTRACTION_PROMPT, images, InvoiceData)
        except ExtractionError as e:
            draft["notes"] = f"PRE-LABEL FAILED, label from scratch: {e}"
            _write_json(paths.labels / f"{rid}.json", _tidy(draft))
            print(f"[{n}/{len(todo)}] {rid}: extraction failed, wrote an empty draft "
                  f"({str(e).splitlines()[0][:120]})")
            failed += 1
            continue
        except Exception as e:  # connection refused, unknown model, ...: stop, don't spin
            print(f"[{n}/{len(todo)}] {rid}: model call failed: {type(e).__name__}: {e}")
            print("Is Ollama running and the model pulled? Stopping.")
            return 1
        draft["label"] = data.model_dump(mode="json")
        _write_json(paths.labels / f"{rid}.json", _tidy(draft))
        cached = " (cache)" if getattr(client, "last_cache_hit", False) else ""
        print(f"[{n}/{len(todo)}] {rid}: {time.perf_counter() - t0:.1f} s{cached}, "
              f"model latency {stats.latency_s:.1f} s, {len(data.line_items)} item(s), "
              f"total {_fmt_money(data.total_amount)}")
    if todo:
        print(f"\nDrafts in {paths.labels}. Review each against its image, then set "
              '"reviewed": true.' + (f" {failed} failed." if failed else ""))
    return 0


def _fmt_money(x: float | None) -> str:
    if x is None:
        return "null"
    if x != int(x):  # e.g. USD export invoices: keep the cents (VN style: 1.234,56)
        return f"{x:,.2f}".replace(",", "_").replace(".", ",").replace("_", ".")
    return f"{x:,.0f}".replace(",", ".")


# ---------------------------------------------------------------- status


def cmd_status(paths: Paths) -> int:
    from src.validator import validate

    imported = _imported_images(paths)
    drafts = _drafts(paths)
    reviewed = 0
    for p in drafts:
        try:
            d = _load_draft(p)
            label = InvoiceData.model_validate(d.get("label", {}))
        except Exception as e:  # bad JSON or a label that doesn't fit the schema
            print(f"{p.stem}  INVALID DRAFT: {str(e).splitlines()[0]}")
            continue
        is_reviewed = d.get("reviewed") is True
        reviewed += is_reviewed
        violations = validate(label)
        line = (f"{p.stem}  {'reviewed' if is_reviewed else 'draft   '}  "
                f"{len(label.line_items):2d} item(s)  total {_fmt_money(label.total_amount):>12s}  ")
        line += f"{len(violations)} rule violation(s)" if violations else "consistent"
        if p.stem not in imported:
            line += "  [image missing]"
        print(line)
        for v in violations:
            print(f"      - {v.rule}: {v.message}")
    undrafted = sorted(set(imported) - {p.stem for p in drafts})
    if undrafted:
        print(f"imported but not drafted: {', '.join(undrafted)}")
    print(f"\n{len(imported)} imported / {len(drafts)} drafted / {reviewed} reviewed "
          f"/ of {EXPECTED_VN}")
    print("Rule violations are advisory: fix typos, but keep printed values even if the "
          "printed arithmetic is wrong (say so in notes).")
    return 0


# ---------------------------------------------------------------- review / approve


def _h(x: object) -> str:
    import html

    return "—" if x is None else html.escape(str(x))


def cmd_review(paths: Paths) -> Path:
    """Write <local>/review.html: each draft's image beside its label, notes and violations.

    The page stays under data/local/ (gitignored) because it shows vn images and values.
    """
    from src.validator import validate

    cards = []
    for p in _drafts(paths):
        try:
            d = _load_draft(p)
            label = InvoiceData.model_validate(d.get("label", {}))
        except Exception as e:  # same tolerance as status
            cards.append(f'<section><h2>{_h(p.stem)}</h2><p class="bad">INVALID DRAFT: {_h(e)}</p></section>')
            continue
        image = os.path.relpath(paths.data / d.get("image", ""), paths.local)
        media = (f'<iframe src="{_h(image)}"></iframe>' if image.endswith(".pdf")
                 else f'<a href="{_h(image)}" target="_blank"><img src="{_h(image)}"></a>')
        fields = d.get("labeled_fields", ALL_LABELED_FIELDS)
        rows = "".join(
            f"<tr><th>{f}</th><td>{_h(getattr(label, f))}</td>"
            f"<td>{'' if f in fields else 'not scored'}</td></tr>"
            for f in SCALAR_FIELDS)
        items = "".join(
            f"<tr><td>{i}</td><td>{_h(it.description)}</td><td>{_h(it.quantity)}</td>"
            f"<td>{_h(it.unit_price)}</td><td>{_h(it.amount)}</td></tr>"
            for i, it in enumerate(label.line_items, 1))
        notes = d.get("notes") or ""
        violations = "".join(f"<li>{_h(v.rule)}: {_h(v.message)}</li>" for v in validate(label))
        state = "reviewed" if d.get("reviewed") is True else "draft"
        flag = " bad" if notes.startswith("UNUSABLE") else (" warn" if "UNSURE" in notes else "")
        cards.append(
            f'<section class="{state}"><h2>{_h(p.stem)} <small>{state} · tier {_h(d.get("tier"))}</small></h2>'
            f'<div class="row"><div class="media">{media}</div><div class="data">'
            f'<p class="notes{flag}">{_h(notes) if notes else "(no notes)"}</p>'
            f'<table>{rows}</table>'
            f'<table class="items"><tr><th>#</th><th>description</th><th>qty</th><th>unit</th><th>amount</th></tr>{items}</table>'
            f'{f"<ul class=viol>{violations}</ul>" if violations else ""}'
            f'</div></div></section>')
    page = f"""<!doctype html><meta charset="utf-8"><title>VN label review</title>
<style>
body{{font:14px system-ui,sans-serif;margin:16px;background:#fafafa;color:#222}}
section{{background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px;margin:0 0 16px}}
section.reviewed{{border-left:6px solid #2a8}} h2{{margin:0 0 8px;font-size:16px}} small{{color:#777;font-weight:normal}}
.row{{display:flex;gap:16px;flex-wrap:wrap}} .media{{flex:1 1 420px}} .data{{flex:1 1 420px;min-width:0}}
img{{max-width:100%;border:1px solid #ccc}} iframe{{width:100%;height:80vh}}
table{{border-collapse:collapse;width:100%;margin:0 0 8px}} td,th{{border:1px solid #e3e3e3;padding:3px 6px;text-align:left;vertical-align:top}}
.notes{{white-space:pre-wrap;background:#f3f3f3;padding:6px}} .warn{{background:#fff4d6}} .bad{{background:#fde2e2}} .viol{{color:#a33}}
</style>
<h1>VN label review</h1>
<p>Check each label against its image. To accept: <code>uv run python scripts/vn_dataset.py approve vn_001 ...</code>
then <code>merge</code>. To fix a value, edit <code>data/local/vn_labels/vn_XXX.json</code> and re-run <code>review</code>.</p>
{"".join(cards)}"""
    out = paths.local / "review.html"
    out.write_text(page, encoding="utf-8")
    print(f"Wrote {out}")
    return out


def cmd_approve(paths: Paths, ids: list[str]) -> int:
    """Set "reviewed": true on the given drafts (after a human has checked them)."""
    missing = [i for i in ids if not (paths.labels / f"{i}.json").is_file()]
    if missing:
        print(f"No draft for: {', '.join(missing)}")
        return 1
    for i in ids:
        p = paths.labels / f"{i}.json"
        d = _load_draft(p)
        d["reviewed"] = True
        _write_json(p, d)
        print(f"{i}: reviewed")
    return 0


# ---------------------------------------------------------------- merge


def draft_to_record(draft: dict, paths: Paths) -> GroundTruthRecord:
    """Build a vn GroundTruthRecord from a reviewed draft; null scalars stay labeled (must be null).

    Raises ValueError with a readable reason if the draft can't be used.
    """
    rid = draft.get("id")
    if not isinstance(rid, str) or not VN_ID.match(rid):
        raise ValueError(f"bad id {rid!r}")
    image = draft.get("image")
    if not isinstance(image, str) or not (paths.data / image).is_file():
        raise ValueError(f"image {image!r} not found under {paths.data}")
    fields = draft.get("labeled_fields", ALL_LABELED_FIELDS)
    bad = [f for f in fields if f not in ALL_LABELED_FIELDS]
    if bad:
        raise ValueError(f"unknown labeled_fields {bad}")
    label = InvoiceData.model_validate(draft.get("label", {}))
    if "line_items" in fields and not label.line_items:
        raise ValueError('"line_items" is labeled but the label has no items '
                         '(add the items, or remove "line_items" from labeled_fields)')
    if label.total_amount is None:
        raise ValueError("total_amount is null (every invoice prints a total)")
    labeled = [f for f in ALL_LABELED_FIELDS if f in fields]  # canonical order, no duplicates
    return GroundTruthRecord(
        id=rid, image=image, subset="vn", tier=draft.get("tier"),
        labeled_fields=labeled, label=label,
    )


def cmd_merge(paths: Paths) -> int:
    records, unreviewed, errors = [], [], []
    for p in _drafts(paths):
        try:
            d = _load_draft(p)
        except (OSError, json.JSONDecodeError) as e:
            errors.append(f"{p.name}: unreadable JSON ({e})")
            continue
        if d.get("reviewed") is not True:
            unreviewed.append(p.stem)
            continue
        if d.get("id") != p.stem:
            errors.append(f"{p.name}: id {d.get('id')!r} doesn't match the file name")
            continue
        try:
            rec = draft_to_record(d, paths)
        except Exception as e:  # ValueError / pydantic.ValidationError
            errors.append(f"{p.name}: {e}")
            continue
        records.append(rec)
        nulls = [f for f in SCALAR_FIELDS if f in rec.labeled_fields and getattr(rec.label, f) is None]
        if nulls:
            print(f"{rec.id}: not printed (scored as must-be-null): {', '.join(nulls)}")
    if errors:
        for e in errors:
            print(f"ERROR: {e}")
        print(f"Merge aborted, {paths.gt} unchanged. Fix the draft(s) above and run merge again.")
        return 1

    gt = GroundTruth(records=sorted(records, key=lambda r: r.id))
    gt = GroundTruth.model_validate(gt.model_dump())  # round-trip through the schema
    _write_json(paths.gt, gt.model_dump(mode="json"))

    if unreviewed:
        print(f"Skipped {len(unreviewed)} unreviewed draft(s): {', '.join(unreviewed)}")
    print(f"Wrote {len(records)} vn record(s) (of {EXPECTED_VN}) to {paths.gt}")
    if cord_gt_path(paths.data).exists():  # the combined set is what the evaluation loads
        combined = load_ground_truth(paths.data)
        print(f"Combined ground truth: {len(combined.records)} records")
    print("Next: uv run python scripts/build_dataset.py check")
    return 0


# ---------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data-dir", type=Path,
                        help="default: data/ (vn files go under <data-dir>/local/)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("import", help="import invoices from the inbox into images/")
    p.add_argument("--inbox", type=Path, help="default: <data-dir>/local/inbox")

    p = sub.add_parser("prelabel", help="draft labels with a local model")
    p.add_argument("--ids", nargs="+", help="e.g. vn_001 vn_002 (default: all imported)")
    p.add_argument("--model", default=DEFAULT_PRELABEL_MODEL)
    p.add_argument("--force", action="store_true", help="overwrite unreviewed drafts")
    p.add_argument("--allow-cloud", action="store_true",
                   help="allow a non-local BASE_URL (only for invoices cleared for the cloud)")

    sub.add_parser("status", help="one line per draft, with rule violations of the label")

    sub.add_parser("review", help="write local/review.html: images beside their labels")

    p = sub.add_parser("approve", help='mark drafts "reviewed": true after checking them')
    p.add_argument("ids", nargs="+", help="e.g. vn_001 vn_002")

    sub.add_parser("merge", help="write reviewed drafts into local/ground_truth_vn.json")

    args = parser.parse_args(argv)
    paths = Paths.make(args.data_dir)
    if args.cmd == "import":
        return cmd_import(paths, args.inbox)
    if args.cmd == "prelabel":
        return cmd_prelabel(paths, args.ids, args.model, args.force, args.allow_cloud)
    if args.cmd == "status":
        return cmd_status(paths)
    if args.cmd == "review":
        cmd_review(paths)
        return 0
    if args.cmd == "approve":
        return cmd_approve(paths, args.ids)
    return cmd_merge(paths)


if __name__ == "__main__":
    sys.exit(main())
