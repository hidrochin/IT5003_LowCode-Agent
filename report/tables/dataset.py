"""Numbers about the dataset itself: CORD exclusions and the composition of the vn subset."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Mapping

from report.tables import common
from report.tables.common import Defs, code, define, tabularx, tex, write


def cord_provenance(defs: Defs) -> None:
    path = common.ROOT / "data" / "cord_provenance.json"
    if not path.exists():
        return
    p = json.loads(path.read_text(encoding="utf-8"))
    counts: Mapping[str, int] = p["exclusion_counts"]
    eligible = p["selection"]["eligible"]
    n_excluded = sum(counts.values())
    n_eligible = sum(len(v) for v in eligible.values())
    define(defs, "data/cord/split", tex(p["split"]))
    define(defs, "data/cord/license", tex(p["license"]))
    define(defs, "data/cord/revision", tex(p["revision"][:10]))
    define(defs, "data/cord/scanned", str(n_excluded + n_eligible
                                          + len(p["selection"]["untiered_5_items_no_charges"])))
    define(defs, "data/cord/excluded", str(n_excluded))
    define(defs, "data/cord/pertier", str(p["selection"]["per_tier"]))
    for tier, ids in eligible.items():
        define(defs, f"data/cord/eligible/{tier}", str(len(ids)))
    for reason, n in counts.items():
        define(defs, f"data/cord/excluded/{reason}", str(n))
    rows = [[code(r), str(n)] for r, n in sorted(counts.items(), key=lambda x: (-x[1], x[0]))]
    rows.append([r"\textbf{Total excluded}", rf"\textbf{{{n_excluded}}}"])
    write("data_cord_exclusions", tabularx("L r", ["Exclusion reason", "Receipts"], rows,
                                           size=r"\small"), ["data/cord_provenance.json"])  # fmt: skip


# Document language of the vn subset: Vietnamese if the label contains Vietnamese letters, else
# English (export invoices). vn_016 is a bilingual Vietnamese VAT-invoice form whose labeled text
# (seller from the logo, item names) is English, so it is set by hand.
_VI_LETTERS = re.compile(
    "[ăâđêôơưạảãáàặẳẵắằậẩẫấầẹẻẽéèệểễếềịỉĩíìọỏõóòộổỗốồợởỡớờụủũúùựửữứừỵỷỹýỳ]", re.IGNORECASE
)
VN_LANGUAGE_OVERRIDES = {"vn_016": "vi"}


def vn_composition(defs: Defs) -> None:
    """Counts describing the private vn subset (no document values leave data/local/)."""
    local = common.ROOT / "data" / "local"
    gt_path = local / "ground_truth_vn.json"
    if not gt_path.exists():
        return
    from src.schema import InvoiceData
    from src.validator import validate

    records = json.loads(gt_path.read_text(encoding="utf-8"))["records"]
    tiers = Counter(r.get("tier") or "untiered" for r in records)
    langs = Counter(
        VN_LANGUAGE_OVERRIDES.get(r["id"])
        or ("vi" if _VI_LETTERS.search(json.dumps(r["label"], ensure_ascii=False)) else "en")
        for r in records
    )
    inconsistent = sum(bool(validate(InvoiceData.model_validate(r["label"]))) for r in records)
    define(defs, "data/vn/records", str(len(records)))
    for tier in ("easy", "hard"):
        define(defs, f"data/vn/tier/{tier}", str(tiers.get(tier, 0)))
    for lang in ("vi", "en"):
        define(defs, f"data/vn/lang/{lang}", str(langs.get(lang, 0)))
    define(defs, "data/vn/items", str(sum(len(r["label"].get("line_items") or []) for r in records)))
    define(defs, "data/vn/maxitems", str(max(len(r["label"].get("line_items") or []) for r in records)))
    define(defs, "data/vn/labelinconsistent", str(inconsistent))
    imap = local / "import_map.json"
    if imap.exists():
        imported = len(json.loads(imap.read_text(encoding="utf-8"))["files"])
        define(defs, "data/vn/imported", str(imported))
        define(defs, "data/vn/dropped", str(imported - len(records)))
