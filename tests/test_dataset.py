"""eval.dataset (the combined CORD + local vn loader), build_dataset check on both files, and the
evaluation's routing of vn records to the local cache. No model calls."""

import json

import pytest

import eval.evaluate as ev
from eval import dataset as ds
from scripts import build_dataset as bd
from src.llm import LLMConfig
from src.schema import (
    SCALAR_FIELDS,
    ExtractionResponse,
    GroundTruth,
    GroundTruthRecord,
    InvoiceData,
)

LABEL = InvoiceData(line_items=[{"description": "Phở bò", "amount": 10}], subtotal=10,
                    total_amount=10)


def rec(rid, subset, image=None, **kw):
    folder = "local/images" if subset == "vn" else "images"
    return GroundTruthRecord(
        id=rid, image=image or f"{folder}/{rid}.jpg", subset=subset,
        tier=kw.pop("tier", "easy" if subset == "cord" else None),
        labeled_fields=kw.pop("labeled_fields", ["total_amount", "line_items"]),
        label=kw.pop("label", LABEL),
    )


def write_gt(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(GroundTruth(records=records).model_dump(mode="json")))


def touch_images(data, records):
    for r in records:
        (data / r.image).parent.mkdir(parents=True, exist_ok=True)
        (data / r.image).write_bytes(b"\xff\xd8")


@pytest.fixture
def data(tmp_path, monkeypatch):
    d = tmp_path / "data"
    monkeypatch.setattr(bd, "ROOT", tmp_path)
    monkeypatch.setattr(bd, "DATA", d)
    monkeypatch.setattr(bd, "IMAGES", d / "images")
    monkeypatch.setattr(bd, "GT_PATH", ds.cord_gt_path(d))
    return d


# ---------------------------------------------------------------- loader


def test_load_combines_cord_and_local_vn(data):
    cord, vn = [rec("cord_001", "cord")], [rec("vn_001", "vn")]
    write_gt(ds.cord_gt_path(data), cord)
    assert [r.id for r in ds.load_ground_truth(data).records] == ["cord_001"]  # no vn file yet
    write_gt(ds.vn_gt_path(data), vn)
    gt = ds.load_ground_truth(data)
    assert [r.id for r in gt.records] == ["cord_001", "vn_001"]
    assert gt.records[1].image == "local/images/vn_001.jpg"


def test_load_rejects_vn_in_tracked_file_and_cord_in_local_file(data):
    write_gt(ds.cord_gt_path(data), [rec("vn_001", "vn")])
    with pytest.raises(ValueError, match="tracked by git"):
        ds.load_ground_truth(data)
    write_gt(ds.cord_gt_path(data), [])
    write_gt(ds.vn_gt_path(data), [rec("cord_001", "cord")])
    with pytest.raises(ValueError, match="only hold vn"):
        ds.load_ground_truth(data)


def test_cache_dir_for(tmp_path):
    assert ds.cache_dir_for("vn", tmp_path) == tmp_path / "local" / "cache"
    assert ds.cache_dir_for("cord", tmp_path) == tmp_path / "cache"
    assert ds.cache_dir_for("vn") == ds.DATA_DIR / "local" / "cache"


def test_real_cord_file_has_no_vn_records():
    gt = GroundTruth.model_validate_json(ds.cord_gt_path().read_text(encoding="utf-8"))
    assert all(r.subset != "vn" for r in gt.records)


# ---------------------------------------------------------------- build_dataset check


def test_check_passes_on_both_files_and_warns_on_vn_count(data, capsys):
    cord = [rec("cord_001", "cord")]
    vn = [rec("vn_001", "vn", labeled_fields=[*SCALAR_FIELDS, "line_items"])]  # nulls labeled
    write_gt(ds.cord_gt_path(data), cord)
    write_gt(ds.vn_gt_path(data), vn)
    touch_images(data, cord + vn)
    assert bd.check() == 0
    out = capsys.readouterr().out
    assert "ground_truth.json + data/local/ground_truth_vn.json: 2 records" in out
    assert "vn subset has 1 records (expected 25)" in out
    assert "is labeled but its value is null" not in out  # must-be-null is fine on vn


def test_check_keeps_null_label_error_for_cord(data, capsys):
    cord = [rec("cord_001", "cord", labeled_fields=["vendor_name", "total_amount"])]
    write_gt(ds.cord_gt_path(data), cord)
    touch_images(data, cord)
    assert bd.check() == 1
    assert "cord_001: vendor_name is labeled but its value is null" in capsys.readouterr().out


def test_check_fails_on_vn_data_outside_local(data, capsys):
    cord = [rec("cord_001", "cord")]
    vn = [rec("vn_001", "vn", image="images/vn_001.jpg")]
    write_gt(ds.cord_gt_path(data), cord)
    write_gt(ds.vn_gt_path(data), vn)
    touch_images(data, cord + vn)
    assert bd.check() == 1
    out = capsys.readouterr().out
    assert "vn_001: vn image images/vn_001.jpg is outside data/local/" in out
    assert "images/vn_001.jpg: vn image in a tracked folder" in out


def test_check_fails_on_vn_record_in_tracked_file(data, capsys):
    write_gt(ds.cord_gt_path(data), [rec("vn_001", "vn")])
    assert bd.check() == 1
    assert "tracked by git" in capsys.readouterr().out


# ---------------------------------------------------------------- evaluate


def test_make_config_hashes_both_files(tmp_path):
    llm = LLMConfig(base_url="http://localhost:11434/v1", api_key="x", model="m")
    kw = dict(records=[], runs=1, max_revisions=2, modes=["single_pass"], data_dir=tmp_path)
    write_gt(ds.cord_gt_path(tmp_path), [rec("cord_001", "cord")])
    config = ev.make_config(llm, **kw)
    assert len(config["ground_truth_sha256"]) == 64 and config["ground_truth_vn_sha256"] is None
    write_gt(ds.vn_gt_path(tmp_path), [rec("vn_001", "vn")])
    config = ev.make_config(llm, **kw)
    assert len(config["ground_truth_vn_sha256"]) == 64
    assert config["ground_truth_vn_sha256"] != config["ground_truth_sha256"]
    md = ev.render_markdown(ev.summarize([], config))
    assert config["ground_truth_vn_sha256"][:12] in md


def response():
    return ExtractionResponse(data=LABEL, is_valid=True, confidence_score=1.0, iterations_used=0,
                              validation_errors=[])


def test_run_benchmark_accepts_modes_per_record():
    records = [rec("cord_001", "cord"), rec("vn_001", "vn")]
    seen = []

    def mode(tag):
        return lambda images, run_id: seen.append(tag) or response()

    by_subset = {"vn": {"single_pass": mode("vn")}, "cord": {"single_pass": mode("cord")}}
    res = ev.run_benchmark(records, lambda gt: by_subset[gt.subset], runs=1,
                           load=lambda gt: [b"img"], log=None)
    assert seen == ["cord", "vn"] and [r.id for r in res] == ["cord_001", "vn_001"]


def test_main_routes_vn_to_the_local_cache(tmp_path, monkeypatch):
    """main() builds one client per subset; vn calls must use data/local/cache/."""
    import src.agent
    import src.llm

    clients = []

    class FakeClient:
        def __init__(self, config, cache_dir=src.llm.DEFAULT_CACHE_DIR, client=None):
            self.config, self.cache_dir = config, cache_dir
            clients.append(self)

    calls = []

    def fake_mode(images, client, run_id, **kw):
        calls.append((images[0], client.cache_dir))
        return response()

    records = [rec("cord_001", "cord"), rec("vn_001", "vn")]
    monkeypatch.setattr(src.llm, "LLMClient", FakeClient)
    monkeypatch.setattr(src.agent, "single_pass", fake_mode)
    monkeypatch.setattr(src.agent, "self_correct", fake_mode)
    monkeypatch.setattr(LLMConfig, "from_env", classmethod(
        lambda cls: LLMConfig(base_url="http://localhost:11434/v1", api_key="x", model="m")))
    monkeypatch.setattr(ev, "load_ground_truth", lambda: GroundTruth(records=records))
    monkeypatch.setattr(ev, "image_loader", lambda: lambda gt: [gt.subset.encode()])

    assert ev.main(["--runs", "1", "--out", str(tmp_path / "results")]) == 0
    assert sorted(c.cache_dir for c in clients) == sorted(
        [ds.cache_dir_for("vn"), ds.cache_dir_for("cord")]
    )
    assert {(img, cache) for img, cache in calls} == {
        (b"vn", ds.DATA_DIR / "local" / "cache"),
        (b"cord", ds.DATA_DIR / "cache"),
    }
    assert len(calls) == 4  # 2 records x 2 modes
    config = json.loads(next((tmp_path / "results").iterdir()).joinpath("config.json").read_text())
    assert config["modes"] == ["single_pass", "self_correct"] and config["status"] == "complete"
