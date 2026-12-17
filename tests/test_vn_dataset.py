import io
import json
from types import SimpleNamespace

import pymupdf
import pytest
from PIL import Image

from eval.dataset import cord_gt_path, load_ground_truth
from scripts import vn_dataset as vd
from src.llm import LLMClient, LLMConfig, load_images
from src.schema import SCALAR_FIELDS, GroundTruth, GroundTruthRecord, InvoiceData

LABEL = {
    "vendor_name": "Quán Phở Hà Nội",
    "invoice_number": None,
    "invoice_date": "2026-12-15",
    "line_items": [{"description": "Phở bò", "quantity": 2, "unit_price": 50000, "amount": 100000}],
    "subtotal": 100000,
    "discount_amount": 0,
    "service_charge": 0,
    "tax_amount": 8000,
    "total_amount": 108000,
}


class FakeOpenAI:
    """Stands in for openai.OpenAI(): returns `content` for every call and counts them."""

    def __init__(self, content=json.dumps(LABEL, ensure_ascii=False)):
        self.content, self.calls = content, 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls += 1
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.content),
                                     finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50),
            model=kwargs["model"],
        )


def make_client(paths, base_url="http://localhost:11434/v1", content=None):
    fake = FakeOpenAI() if content is None else FakeOpenAI(content)
    config = LLMConfig(base_url=base_url, api_key="x", model="gemma4-12b-32k",
                       reasoning_effort="none")
    return LLMClient(config, cache_dir=paths.prelabel_cache, client=fake), fake


@pytest.fixture
def paths(tmp_path):
    p = vd.Paths.make(tmp_path / "data")
    p.inbox.mkdir(parents=True)
    return p


def jpeg_with_metadata(size=(200, 100), orientation=6) -> bytes:
    img = Image.new("RGB", size, (255, 0, 0))
    img.paste((0, 0, 255), (0, 0, size[0] // 2, size[1]))  # left half blue
    exif = Image.Exif()
    exif[0x0112] = orientation  # Orientation: 6 = rotate 90° clockwise to display
    exif[0x010F] = "SecretPhoneMaker"  # Make
    exif[0x8825] = {1: "N", 2: (21.0, 1.0, 30.0)}  # GPSInfo
    buf = io.BytesIO()
    img.save(buf, "JPEG", exif=exif)
    return buf.getvalue()


def pdf_with_metadata() -> bytes:
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "HOA DON 100.000")
    doc.set_metadata({"author": "SecretAuthor", "producer": "SecretProducer",
                      "creator": "SecretCreator", "title": "SecretTitle"})
    doc.set_xml_metadata('<x:xmpmeta xmlns:x="adobe:ns:meta/">SecretXMP</x:xmpmeta>')
    return doc.tobytes()


def write_draft(paths, rid, reviewed=True, label=None, **extra):
    paths.images.mkdir(parents=True, exist_ok=True)
    (paths.images / f"{rid}.jpg").write_bytes(jpeg_with_metadata())
    draft = {
        "id": rid, "image": f"local/images/{rid}.jpg", "reviewed": reviewed,
        "prelabel_model": "gemma4-12b-32k", "notes": "",
        "labeled_fields": list(vd.ALL_LABELED_FIELDS), "label": label or LABEL, **extra,
    }
    vd._write_json(paths.labels / f"{rid}.json", draft)
    return draft


def write_cord_gt(paths):
    rec = GroundTruthRecord(
        id="cord_001", image="images/cord_001.jpg", subset="cord", tier="easy",
        labeled_fields=["total_amount", "line_items"],
        label=InvoiceData(line_items=[{"description": "A", "amount": 10}], total_amount=10),
    )
    vd._write_json(cord_gt_path(paths.data), GroundTruth(records=[rec]).model_dump(mode="json"))
    (paths.data / "images").mkdir(parents=True, exist_ok=True)
    (paths.data / "images" / "cord_001.jpg").write_bytes(jpeg_with_metadata())
    return rec


def test_all_vn_paths_are_under_local(paths):
    local = paths.data / "local"
    for p in (paths.images, paths.labels, paths.gt, paths.inbox, paths.import_map,
              paths.prelabel_cache):
        assert p.is_relative_to(local), p


# ---------------------------------------------------------------- import


def test_import_rotates_strips_metadata_and_maps(paths):
    (paths.inbox / "b_photo.jpg").write_bytes(jpeg_with_metadata())
    (paths.inbox / "a_scan.pdf").write_bytes(pdf_with_metadata())
    assert vd.cmd_import(paths) == 0

    # sorted filename order: a_scan.pdf -> vn_001, b_photo.jpg -> vn_002
    out = paths.images / "vn_002.jpg"
    raw = out.read_bytes()
    with Image.open(out) as img:
        assert img.format == "JPEG"
        assert img.size == (100, 200)  # orientation applied
        assert not img.getexif()
        assert "exif" not in img.info and "icc_profile" not in img.info
        assert img.getpixel((50, 5))[2] > 200  # blue (left half) is now on top
    assert b"SecretPhoneMaker" not in raw and b"Exif" not in raw

    mapping = json.loads(paths.import_map.read_text())["files"]
    assert [(e["source"], e["id"], e["image"]) for e in mapping] == [
        ("a_scan.pdf", "vn_001", "local/images/vn_001.pdf"),
        ("b_photo.jpg", "vn_002", "local/images/vn_002.jpg"),
    ]


def test_import_strips_pdf_metadata_and_page_still_renders(paths):
    src = pdf_with_metadata()
    with pymupdf.open(stream=src, filetype="pdf") as doc:  # the fixture really carries it
        assert doc.metadata["author"] == "SecretAuthor" and "SecretXMP" in doc.get_xml_metadata()
    (paths.inbox / "scan.pdf").write_bytes(src)
    vd.cmd_import(paths)

    out = paths.images / "vn_001.pdf"
    raw = out.read_bytes()
    for secret in (b"SecretAuthor", b"SecretProducer", b"SecretCreator", b"SecretTitle",
                   b"SecretXMP"):
        assert secret not in raw
    with pymupdf.open(out) as doc:
        assert not any(v for k, v in doc.metadata.items() if k not in ("format", "encryption"))
        assert doc.get_xml_metadata() == ""
        assert doc.page_count == 1
        assert "HOA DON 100.000" in doc[0].get_text()
        pix = doc[0].get_pixmap(dpi=50)
        assert min(pix.samples) < 128  # the text rendered as dark pixels
    assert load_images(out)[0][:2] == b"\xff\xd8"


def test_import_caps_longest_side(paths):
    buf = io.BytesIO()
    Image.new("RGBA", (3200, 1000), (0, 0, 0, 0)).save(buf, "PNG")
    (paths.inbox / "wide.png").write_bytes(buf.getvalue())
    vd.cmd_import(paths)
    with Image.open(paths.images / "vn_001.jpg") as img:
        assert img.size == (1600, 500) and img.mode == "RGB"


def test_import_dedupes_by_sha_and_continues_numbering(paths, capsys):
    data = jpeg_with_metadata()
    (paths.inbox / "one.jpg").write_bytes(data)
    vd.cmd_import(paths)
    (paths.inbox / "one_copy.jpeg").write_bytes(data)  # same bytes, new name
    (paths.inbox / "two.jpg").write_bytes(jpeg_with_metadata(size=(300, 100)))
    vd.cmd_import(paths)
    out = capsys.readouterr().out
    assert "one.jpg: already imported as vn_001" in out
    assert "one_copy.jpeg: already imported as vn_001" in out
    assert sorted(p.name for p in paths.images.iterdir()) == ["vn_001.jpg", "vn_002.jpg"]
    assert len(json.loads(paths.import_map.read_text())["files"]) == 2


def test_import_skips_heic_and_unreadable(paths, capsys):
    (paths.inbox / "IMG_0001.HEIC").write_bytes(b"\x00\x00\x00\x18ftypheic")
    (paths.inbox / "broken.jpg").write_bytes(b"not an image")
    (paths.inbox / "broken.pdf").write_bytes(b"%PDF-1.7 garbage")
    (paths.inbox / ".DS_Store").write_bytes(b"x")
    vd.cmd_import(paths)
    out = capsys.readouterr().out
    assert "IMG_0001.HEIC: unsupported type .heic - export it as JPEG" in out
    assert "broken.jpg: unreadable" in out and "broken.pdf: unreadable" in out
    assert not paths.images.exists() or not any(paths.images.iterdir())
    assert not paths.import_map.exists()


# ---------------------------------------------------------------- prelabel


def import_one(paths):
    (paths.inbox / "x.jpg").write_bytes(jpeg_with_metadata())
    vd.cmd_import(paths)


def test_prelabel_writes_draft(paths):
    import_one(paths)
    client, fake = make_client(paths)
    assert vd.cmd_prelabel(paths, client=client) == 0
    draft = json.loads((paths.labels / "vn_001.json").read_text())
    assert draft["id"] == "vn_001" and draft["image"] == "local/images/vn_001.jpg"
    assert draft["reviewed"] is False and draft["notes"] == ""
    assert draft["prelabel_model"] == "gemma4-12b-32k"
    assert draft["labeled_fields"] == [*SCALAR_FIELDS, "line_items"]
    assert InvoiceData.model_validate(draft["label"]) == InvoiceData.model_validate(LABEL)
    assert draft["label"]["total_amount"] == 108000  # written as an int, easy to edit
    assert fake.calls == 1
    assert any(paths.prelabel_cache.rglob("*.json"))  # model responses cached locally


def test_prelabel_skips_existing_and_never_overwrites_reviewed(paths):
    import_one(paths)
    client, fake = make_client(paths)
    vd.cmd_prelabel(paths, client=client)
    path = paths.labels / "vn_001.json"
    draft = json.loads(path.read_text())
    draft["label"]["total_amount"] = 1  # a human edit
    path.write_text(json.dumps(draft))

    vd.cmd_prelabel(paths, client=client)  # exists, no --force -> untouched
    assert json.loads(path.read_text())["label"]["total_amount"] == 1

    vd.cmd_prelabel(paths, client=client, force=True)  # --force redoes an unreviewed draft
    assert json.loads(path.read_text())["label"]["total_amount"] == 108000

    draft = json.loads(path.read_text())
    draft["reviewed"], draft["label"]["total_amount"] = True, 2
    path.write_text(json.dumps(draft))
    vd.cmd_prelabel(paths, client=client, force=True)  # reviewed: never overwritten
    assert json.loads(path.read_text())["label"]["total_amount"] == 2


def test_prelabel_refuses_cloud_url(paths, capsys):
    import_one(paths)
    client, fake = make_client(paths, base_url="https://generativelanguage.googleapis.com/v1beta/openai/")
    assert vd.cmd_prelabel(paths, client=client) == 2
    assert "REFUSED" in capsys.readouterr().out
    assert fake.calls == 0 and not (paths.labels / "vn_001.json").exists()

    assert vd.cmd_prelabel(paths, client=client, allow_cloud=True) == 0
    assert fake.calls == 1


@pytest.mark.parametrize(
    "url,local",
    [
        ("http://localhost:11434/v1", True),
        ("http://127.0.0.1:11434/v1", True),
        ("http://host.docker.internal:11434/v1", True),
        ("https://generativelanguage.googleapis.com/v1beta/openai/", False),
        ("http://localhost.evil.com/v1", False),
    ],
)
def test_is_local_url(url, local):
    assert vd.is_local_url(url) is local


def test_prelabel_extraction_error_writes_empty_draft(paths):
    import_one(paths)
    client, _ = make_client(paths, content="sorry, I cannot read this")
    vd.cmd_prelabel(paths, client=client)
    draft = json.loads((paths.labels / "vn_001.json").read_text())
    assert draft["reviewed"] is False
    assert "PRE-LABEL FAILED" in draft["notes"]
    assert InvoiceData.model_validate(draft["label"]) == InvoiceData()


def test_prelabel_unknown_id(paths):
    client, fake = make_client(paths)
    assert vd.cmd_prelabel(paths, ids=["vn_009"], client=client) == 1
    assert fake.calls == 0


# ---------------------------------------------------------------- status


def test_status_reports_label_violations(paths, capsys):
    bad = {**LABEL, "total_amount": 999}
    write_draft(paths, "vn_001", reviewed=False, label=bad)
    write_draft(paths, "vn_002", reviewed=True)
    assert vd.cmd_status(paths) == 0
    out = capsys.readouterr().out
    assert "vn_001  draft" in out and "grand_total" in out
    assert "vn_002  reviewed" in out and "consistent" in out
    assert "2 imported / 2 drafted / 1 reviewed / of 25" in out


# ---------------------------------------------------------------- review / approve


def test_review_page_stays_local_and_shows_labels(paths):
    write_draft(paths, "vn_001", reviewed=False, notes="UNSURE: tax_amount <b>")
    write_draft(paths, "vn_002", reviewed=True)
    out = vd.cmd_review(paths)
    assert out == paths.local / "review.html"
    page = out.read_text()
    assert 'src="images/vn_001.jpg"' in page  # relative to local/, where the page lives
    assert "UNSURE: tax_amount &lt;b&gt;" in page  # escaped
    assert 'class="reviewed"' in page and 'class="draft"' in page


def test_approve_marks_reviewed(paths, capsys):
    write_draft(paths, "vn_001", reviewed=False)
    assert vd.cmd_approve(paths, ["vn_001"]) == 0
    assert json.loads((paths.labels / "vn_001.json").read_text())["reviewed"] is True
    assert vd.cmd_approve(paths, ["vn_009"]) == 1
    assert "No draft for: vn_009" in capsys.readouterr().out


# ---------------------------------------------------------------- merge


def test_merge_writes_only_the_local_vn_file_and_is_idempotent(paths, capsys):
    write_cord_gt(paths)
    cord_before = cord_gt_path(paths.data).read_text()
    write_draft(paths, "vn_002", reviewed=True, tier="hard")
    write_draft(paths, "vn_001", reviewed=False)
    assert vd.cmd_merge(paths) == 0
    out = capsys.readouterr().out
    assert "Skipped 1 unreviewed draft(s): vn_001" in out
    assert "not printed (scored as must-be-null): invoice_number" in out

    assert cord_gt_path(paths.data).read_text() == cord_before  # tracked file untouched
    first = paths.gt.read_text()
    gt = GroundTruth.model_validate_json(first)
    assert [r.id for r in gt.records] == ["vn_002"]
    vn = gt.records[0]
    assert vn.subset == "vn" and vn.tier == "hard" and vn.image == "local/images/vn_002.jpg"
    assert (paths.data / vn.image).is_file()  # relative to data/, like CORD
    assert vn.label == InvoiceData.model_validate(LABEL)
    # invoice_number is null (not printed) and stays labeled: scored as must-be-null
    assert vn.label.invoice_number is None
    assert vn.labeled_fields == list(vd.ALL_LABELED_FIELDS)
    assert [r.id for r in load_ground_truth(paths.data).records] == ["cord_001", "vn_002"]

    assert vd.cmd_merge(paths) == 0
    assert paths.gt.read_text() == first  # idempotent


def test_merge_replaces_old_vn_records(paths):
    write_draft(paths, "vn_001")
    vd.cmd_merge(paths)
    (paths.labels / "vn_001.json").unlink()
    write_draft(paths, "vn_002")
    vd.cmd_merge(paths)
    gt = GroundTruth.model_validate_json(paths.gt.read_text())
    assert [r.id for r in gt.records] == ["vn_002"]


def test_merge_respects_fields_removed_by_reviewer(paths):
    draft = write_draft(paths, "vn_001")
    draft["labeled_fields"] = ["line_items", "total_amount", "invoice_number"]  # any order
    vd._write_json(paths.labels / "vn_001.json", draft)
    vd.cmd_merge(paths)
    gt = GroundTruth.model_validate_json(paths.gt.read_text())
    assert gt.records[0].labeled_fields == ["invoice_number", "total_amount", "line_items"]


def test_merge_aborts_on_invalid_reviewed_draft(paths, capsys):
    write_draft(paths, "vn_002")
    vd.cmd_merge(paths)
    before = paths.gt.read_text()
    write_draft(paths, "vn_001", label={**LABEL, "line_items": []})
    assert vd.cmd_merge(paths) == 1
    assert "line_items" in capsys.readouterr().out
    assert paths.gt.read_text() == before


def test_merge_without_cord_file(paths):
    write_draft(paths, "vn_001")
    assert vd.cmd_merge(paths) == 0
    assert len(GroundTruth.model_validate_json(paths.gt.read_text()).records) == 1


def test_cli_parses_paths(paths, capsys):
    write_draft(paths, "vn_001")
    rc = vd.main(["--data-dir", str(paths.data), "status"])
    assert rc == 0 and "1 imported / 1 drafted / 1 reviewed" in capsys.readouterr().out
