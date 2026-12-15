"""Where the frozen dataset lives, and the one loader that combines its two files.

The repository is public, so the Vietnamese (`vn`) data never enters git: its images, label
drafts, ground truth and every model response about it live under data/local/ (gitignored).

    data/ground_truth.json            CORD records only (tracked)
    data/images/cord_NNN.jpg          CORD images (tracked)
    data/cache/                       evaluation response cache for CORD (tracked)
    data/local/ground_truth_vn.json   vn records (local only)
    data/local/images/vn_XXX.jpg|pdf  vn images; a record's `image` is "local/images/vn_XXX.jpg"
    data/local/cache/                 evaluation response cache for vn
    data/local/vn_labels/             label drafts; data/local/inbox/, import_map.json and
                                      prelabel_cache/ belong to scripts/vn_dataset.py

Every `image` path is relative to the data directory, so `data_dir / record.image` works for
both subsets.
"""

from __future__ import annotations

from pathlib import Path

from src.schema import GroundTruth

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

LOCAL_SUBSET = "vn"  # the subset that must stay on this machine


def cord_gt_path(data_dir: Path = DATA_DIR) -> Path:
    return Path(data_dir) / "ground_truth.json"


def local_dir(data_dir: Path = DATA_DIR) -> Path:
    return Path(data_dir) / "local"


def vn_gt_path(data_dir: Path = DATA_DIR) -> Path:
    return local_dir(data_dir) / "ground_truth_vn.json"


def vn_images_dir(data_dir: Path = DATA_DIR) -> Path:
    return local_dir(data_dir) / "images"


def cache_dir_for(subset: str, data_dir: Path = DATA_DIR) -> Path:
    """Evaluation response cache: vn answers stay local, CORD answers go to the tracked cache."""
    if subset == LOCAL_SUBSET:
        return local_dir(data_dir) / "cache"
    return Path(data_dir) / "cache"


def _read(path: Path) -> GroundTruth:
    return GroundTruth.model_validate_json(path.read_text(encoding="utf-8"))


def load_ground_truth(data_dir: Path = DATA_DIR) -> GroundTruth:
    """CORD file + the vn file if it exists, combined (CORD records first, each file's order kept).

    Raises FileNotFoundError if the CORD file is missing, ValueError if a vn record sits in the
    tracked file or a non-vn record in the local one, and pydantic.ValidationError on bad JSON.
    """
    cord = _read(cord_gt_path(data_dir))
    leaked = [r.id for r in cord.records if r.subset == LOCAL_SUBSET]
    if leaked:
        raise ValueError(
            f"{cord_gt_path(data_dir)} is tracked by git but holds vn record(s) {leaked}; "
            f"they belong in {vn_gt_path(data_dir)}"
        )
    records = list(cord.records)
    vn_path = vn_gt_path(data_dir)
    if vn_path.exists():
        vn = _read(vn_path)
        foreign = [r.id for r in vn.records if r.subset != LOCAL_SUBSET]
        if foreign:
            raise ValueError(f"{vn_path} may only hold vn records, found {foreign}")
        records += vn.records
    return GroundTruth(version=cord.version, records=records)
