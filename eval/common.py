"""What the two benchmark commands (`eval.evaluate`, `eval.planted`) share: choosing records, the
run configuration, writing a results directory, and small Markdown helpers.

Like them, this module does not import the agent or create a model client.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO
from urllib.parse import urlsplit

from eval.dataset import DATA_DIR, cord_gt_path, vn_gt_path
from src.llm import PROJECT_ROOT, LLMConfig, load_images
from src.schema import GroundTruthRecord

RESULTS_DIR = PROJECT_ROOT / "results"

Loader = Callable[[GroundTruthRecord], list[bytes]]
Log = Callable[[str], None]


def stderr_log(line: str) -> None:
    # Looks up sys.stderr at call time so redirection (and pytest's capsys) sees the output.
    print(line, file=sys.stderr, flush=True)


# ---------------------------------------------------------------- choosing records


def select_records(
    records: Sequence[GroundTruthRecord],
    subset: str = "all",
    ids: Sequence[str] | None = None,
    limit: int | None = None,
) -> list[GroundTruthRecord]:
    """Filter by subset and ids (dataset order is kept), then keep the first `limit`."""
    if ids:
        missing = sorted(set(ids) - {r.id for r in records})
        if missing:
            raise ValueError(f"unknown record id(s): {', '.join(missing)}")
    out = [r for r in records if subset in ("all", r.subset) and (not ids or r.id in ids)]
    return out[:limit] if limit is not None else out


def image_loader(data_dir: Path = DATA_DIR) -> Loader:
    """Default loader: `src.llm.load_images(data_dir / gt.image)`."""
    return lambda gt: load_images(data_dir / gt.image)


def add_selection_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--subset", choices=["all", "vn", "cord"], default="all")
    p.add_argument(
        "--ids", nargs="+", metavar="ID", help="only these record ids, e.g. cord_001 vn_003"
    )
    p.add_argument("--limit", type=int, help="only the first N selected records")
    p.add_argument("--max-revisions", type=int, default=2, help="revision cap (default 2)")


def add_output_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--out", type=Path, default=RESULTS_DIR, help="parent results directory")
    p.add_argument(
        "--report",
        type=Path,
        metavar="DIR",
        help="rebuild summary.json/summary.md in DIR from its .jsonl files, no model calls",
    )


# ---------------------------------------------------------------- run configuration


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=10, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def base_url_host(url: str) -> str:
    """Host[:port] only — never userinfo, path or query, where a key could hide."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    return f"{host}:{parts.port}" if parts.port else host


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def make_config(
    llm: LLMConfig,
    *,
    records: Sequence[GroundTruthRecord],
    runs: int,
    max_revisions: int,
    modes: Sequence[str],
    subset: str = "all",
    data_dir: Path = DATA_DIR,
) -> dict[str, Any]:
    """Run configuration for config.json. The API key is deliberately never copied.

    Both ground-truth files are hashed; the vn hash is None when the local file is absent.
    """
    from src.prompts import PROMPT_VERSION

    status = _git("status", "--porcelain")
    return {
        "model": llm.model,
        "base_url_host": base_url_host(llm.base_url),
        "reasoning_effort": llm.reasoning_effort,
        "temperature": llm.temperature,
        "max_tokens": llm.max_tokens,
        "prompt_version": PROMPT_VERSION,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "ground_truth_sha256": _sha256_file(cord_gt_path(data_dir))
        if cord_gt_path(data_dir).exists()
        else None,
        "ground_truth_vn_sha256": _sha256_file(vn_gt_path(data_dir))
        if vn_gt_path(data_dir).exists()
        else None,
        "runs": runs,
        "max_revisions": max_revisions,
        "modes": list(modes),
        "subset": subset,
        "record_ids": [r.id for r in records],
        "started_at": None,
        "finished_at": None,
        "status": None,
    }


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", s).strip("-") or "model"


# ---------------------------------------------------------------- results directory


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(f: TextIO, row: Mapping[str, Any]) -> None:
    """One line per result, flushed at once, so an interrupted run loses nothing."""
    f.write(json.dumps(row, ensure_ascii=False) + "\n")
    f.flush()


def write_summary_files(out_dir: Path, summary: Mapping[str, Any], markdown: str) -> None:
    write_json(out_dir / "summary.json", summary)
    (out_dir / "summary.md").write_text(markdown, encoding="utf-8")


def read_run(out_dir: Path, names: Sequence[str]) -> tuple[list[list[dict]], dict | None]:
    """The rows of each .jsonl file of a finished run, and its config.json if there is one."""
    for name in names:
        if not (out_dir / name).exists():
            raise FileNotFoundError(f"{out_dir / name} not found")
    config_path = out_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else None
    return [read_jsonl(out_dir / name) for name in names], config


@contextmanager
def tracked_run(
    out_dir: Path, config: dict[str, Any], finish: Callable[[], None]
) -> Iterator[None]:
    """Create `out_dir` and keep the state of the run in config.json: "running", then "complete"
    or "interrupted". `finish` writes the summary, also of an interrupted run."""
    out_dir.mkdir(parents=True, exist_ok=False)
    config["started_at"], config["status"] = now(), "running"
    write_json(out_dir / "config.json", config)
    status = "interrupted"
    try:
        yield
        status = "complete"
    finally:
        config["finished_at"], config["status"] = now(), status
        write_json(out_dir / "config.json", config)
        finish()


def run_and_report(out_dir: Path, run: Callable[[], Any]) -> int:
    """Exit code of a command that runs `run` and writes its results into `out_dir`."""
    try:
        run()
    except KeyboardInterrupt:
        print(
            f"\nInterrupted; partial summary in {out_dir}. Re-running replays cached calls.",
            file=sys.stderr,
        )
        return 130
    print(f"Wrote {out_dir / 'summary.md'}")
    return 0


# ---------------------------------------------------------------- Markdown


def num(x: float | None, fmt: str) -> str:
    return "—" if x is None else format(x, fmt)


def table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---"] + ["--:"] * (len(header) - 1)) + "|",
        *("| " + " | ".join(row) + " |" for row in rows),
    ]
