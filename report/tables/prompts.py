"""The prompts printed in the appendix."""

from __future__ import annotations

import json
import re
import textwrap
from collections.abc import Sequence
from pathlib import Path

from report.tables import common
from report.tables.common import tex

PROMPT_WIDTH = 92


def _wrap(text: str, width: int = PROMPT_WIDTH) -> str:
    """Hard-wrap long lines for a verbatim listing, keeping each line's indentation."""
    out = []
    for line in text.splitlines():
        indent = len(line) - len(line.lstrip(" "))
        out += textwrap.wrap(line, width, subsequent_indent=" " * (indent + 3),
                             break_long_words=True, break_on_hyphens=False) or [""]  # fmt: skip
    return "\n".join(out) + "\n"


def prompt_files(planted_dirs: Sequence[Path]) -> None:
    """The extraction prompt as sent to the model, and one real revision prompt (CORD only).

    The revision example is rebuilt from a planted trial whose plant broke `subtotal_sum`
    (preferring cord_026, the case study), so it shows how a rule flags fields.
    """
    from src.prompts import EXTRACTION_PROMPT, PROMPT_VERSION, revision_prompt
    from src.schema import InvoiceData
    from src.validator import validate

    (common.OUT / "prompt_extraction.txt").write_text(_wrap(EXTRACTION_PROMPT), encoding="utf-8")
    define_global = [f"\\resdef{{prompt/version}}{{{tex(PROMPT_VERSION)}}}"]
    for run_dir in planted_dirs:
        plans = {}
        with (run_dir / "plans.jsonl").open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    p = json.loads(line)
                    plans[p["id"]] = p
        candidates = []
        with (run_dir / "trials.jsonl").open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    t = json.loads(line)
                    if t["id"].startswith("cord_") and t["plant"]["rules"] == ["subtotal_sum"]:
                        candidates.append(t)
        if not candidates:
            continue
        t = next((c for c in candidates if c["id"] == "cord_026"), candidates[0])
        source = InvoiceData.model_validate(plans[t["id"]]["source"])
        plant = t["plant"]
        planted = source.model_copy(deep=True)
        m = re.match(r"^line_items\[(\d+)\]\.(\w+)$", plant["path"])
        if m:
            setattr(planted.line_items[int(m[1])], m[2], plant["planted"])
        else:
            setattr(planted, plant["path"], plant["planted"])
        text = revision_prompt(planted, validate(planted))
        (common.OUT / "prompt_revision_example.txt").write_text(_wrap(text), encoding="utf-8")
        define_global.append(f"\\resdef{{prompt/revisionexample}}{{{tex(t['id'])}}}")
        break
    with (common.OUT / "results.tex").open("a", encoding="utf-8") as f:
        f.write("\n".join(define_global) + "\n")
