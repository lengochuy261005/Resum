"""Word-level agreement of cvparse.pdf_layout with the YOLO ground-truth boxes.

Each PDF word on a labelled page gets the GT class of the smallest YOLO box holding its
centre (words outside every box are skipped) and the predicted class of the rule line
holding its centre. Score = share of words where both agree.

    python -m training.eval_pdf_rules            # test + val
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import CLASS_NAMES, DATASET_DIR  # noqa: E402
from cvparse.pdf_layout import SectionParser  # noqa: E402


def inside(x, y, b):
    return b[0] <= x <= b[2] and b[1] <= y <= b[3]


def score(split: str, parser: SectionParser) -> tuple[int, int, Counter]:
    ok = total = 0
    errors: Counter = Counter()
    for lab_file in sorted((DATASET_DIR / "labels" / split).glob("*.txt")):
        cv, page_no = re.match(r"(CV_\d+)_page_(\d+)", lab_file.stem).groups()
        pdf, page = ROOT / "data" / "raw" / "cv" / f"{cv}.pdf", int(page_no) - 1
        with fitz.open(pdf) as doc:
            pg = doc[page]
            W, H = pg.rect.width, pg.rect.height
            words = pg.get_text("words")
        gt = []
        for row in lab_file.read_text().split("\n"):
            if row.strip():
                c, x, y, w, h = map(float, row.split())
                gt.append((w * h, CLASS_NAMES[int(c)], ((x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H)))
        gt.sort()
        pred = [(lab, ln.bbox) for lab, _, ln in parser.label_lines(pdf) if ln.page == page]
        for w in words:
            cx, cy = (w[0] + w[2]) / 2, (w[1] + w[3]) / 2
            g = next((lab for _, lab, b in gt if inside(cx, cy, b)), None)
            if g is None:
                continue
            p = next((lab for lab, b in pred if inside(cx, cy, b)), "NONE")
            total += 1
            ok += p == g
            if p != g:
                errors[(g, p)] += 1
    return ok, total, errors


if __name__ == "__main__":
    parser = SectionParser()
    for split in sys.argv[1:] or ["test", "val"]:
        ok, total, errors = score(split, parser)
        print(f"{split}: {ok}/{total} = {ok / max(total, 1):.1%}")
        print("  top errors (gt -> pred):", ", ".join(f"{g}->{p} {n}" for (g, p), n in errors.most_common(6)))
