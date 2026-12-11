"""Audit the YOLO layout boxes of a dataset (default config.DATASET_DIR) against the PDF text layer.

Box checks (all pages):    invalid / tiny, duplicate (IoU >= 0.8), overlapping boxes of different classes.
Text checks (PDF pages):    empty box (no word centre inside), word cut by a box edge, text line with no box,
                            text line split between classes, heading keyword whose box has another class,
                            NAME / CONTACT boxes whose text does not look like a name / contact.

    python scripts/audit_layout_boxes.py                      # -> outputs/layout_audit/<date>/issues.tsv, summary.json

Read-only: writes only to --out.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import CLASS_NAMES, DATASET_DIR  # noqa: E402
from cvparse.regex_fields import find_fields  # noqa: E402
from training.layout_lines import build_doc, split_cvs  # noqa: E402
from cvparse.pdf_layout import SectionParser  # noqa: E402

COLS = ["split", "cv", "page", "check", "box_class", "other_class", "box", "text"]


def read_boxes(lab: Path) -> list[list]:
    """[cls_name, x1, y1, x2, y2] normalized."""
    out = []
    for row in lab.read_text().split("\n"):
        if row.strip():
            c, x, y, w, h = map(float, row.split())
            out.append([CLASS_NAMES[int(c)], x - w / 2, y - h / 2, x + w / 2, y + h / 2])
    return out


def area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def inter(a, b) -> float:
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def iou(a, b) -> float:
    i = inter(a, b)
    return i / (area(a) + area(b) - i + 1e-12)


def fmt(b) -> str:
    return " ".join(f"{v:.3f}" for v in b)


def box_checks(boxes: list[list]) -> list[tuple]:
    """(check, class, other_class, box) for invalid, duplicate and overlapping boxes."""
    out = []
    for i, (c, *b) in enumerate(boxes):
        if area(b) < 1e-4 or min(b) < -0.01 or max(b) > 1.01:
            out.append(("invalid_box", c, "", b))
        for c2, *b2 in boxes[i + 1:]:
            if iou(b, b2) >= 0.8:
                out.append(("duplicate_same" if c == c2 else "duplicate_diff", c, c2, b))
            elif c != c2 and inter(b, b2) >= 0.3 * min(area(b), area(b2)):
                out.append(("overlap_diff", c, c2, b))
    return out


def text_checks(doc, page: int, boxes: list[list]) -> list[tuple]:
    """Checks that need the PDF words / lines of one page."""
    W, H = doc.page_size[page]
    words = [(w[0] / W, w[1] / H, w[2] / W, w[3] / H, w[4]) for w in doc._words[page]]
    out = []
    for c, *b in boxes:
        inside = [w for w in words if b[0] <= (w[0] + w[2]) / 2 <= b[2] and b[1] <= (w[1] + w[3]) / 2 <= b[3]]
        if not inside:
            out.append(("empty_box", c, "", b, ""))
            continue
        text = " ".join(w[4] for w in inside)
        # word with its centre inside but sticking out by more than 30 % of its width / height
        cut = [w[4] for w in inside if inter(b, w[:4]) < 0.7 * area(w[:4])]
        if cut:
            out.append(("word_cut_by_edge", c, "", b, " ".join(cut)[:120]))
        fields = {f[0] for f in find_fields(text)}
        if c == "NAME" and (len(text.split()) > 6 or fields & {"EMAIL", "PHONE", "URL"}):
            out.append(("name_box_not_name", c, "", b, text[:120]))
        if c == "CONTACT" and not fields & {"EMAIL", "PHONE", "URL", "DATE"} and len(text.split()) > 3:
            out.append(("contact_box_no_contact", c, "", b, text[:120]))
        if c in ("NAME", "JOB_TITLE", "SUMMARY") and fields & {"EMAIL", "PHONE"}:
            out.append(("contact_in_other_box", c, "CONTACT", b, text[:120]))
    for ln in (x for x in doc.lines if x.page == page):
        lb = (ln.bbox[0] / W, ln.bbox[1] / H, ln.bbox[2] / W, ln.bbox[3] / H)
        if sum(ch.isalnum() for ch in ln.text) < 2:
            continue
        if ln.gt is None:
            out.append(("line_without_box", "", ln.rule, lb, ln.text[:120]))
            continue
        kinds = set(ln.gt_words)
        if len(kinds) > 1 or len(ln.gt_words) < len(ln.text.split()) * 0.5:
            out.append(("line_split", ln.gt, "/".join(sorted(kinds)), lb, ln.text[:120]))
        if ln.dict_label and ln.looks_heading and ln.dict_label != ln.gt and ln.gt not in ("NAME", "JOB_TITLE"):
            out.append(("heading_class_mismatch", ln.gt, ln.dict_label, lb, ln.text[:120]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=DATASET_DIR)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "layout_audit" / date.today().isoformat())
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    parser = SectionParser()
    rows, pages, no_text = [], 0, []
    for split in ("train", "val", "test"):
        label_dir = args.dataset / "labels" / split
        for cv in split_cvs(split):
            doc = build_doc(parser, cv, label_dir)
            for lab in sorted(label_dir.glob(f"{cv}_page_*.txt")):
                page = int(lab.stem.rsplit("_", 1)[1]) - 1
                pages += 1
                boxes = read_boxes(lab)
                if not boxes:
                    rows.append([split, cv, page + 1, "page_without_boxes", "", "", "", ""])
                for chk, c, c2, b in box_checks(boxes):
                    rows.append([split, cv, page + 1, chk, c, c2, fmt(b), ""])
                if doc is None or page not in doc.page_size or not doc._words[page]:
                    no_text.append(f"{cv}_p{page + 1}")
                    continue
                for chk, c, c2, b, t in text_checks(doc, page, boxes):
                    rows.append([split, cv, page + 1, chk, c, c2, fmt(b), t])
    with (args.out / "issues.tsv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(COLS)
        w.writerows(rows)
    summary = {"dataset": str(args.dataset), "pages": pages, "pages_without_text_layer": no_text,
               "issues": dict(Counter(r[3] for r in rows)),
               "cvs_with_issues": len({r[1] for r in rows}),
               "heading_mismatch_pairs": dict(Counter(f"{r[4]}->{r[5]}" for r in rows
                                                      if r[3] == "heading_class_mismatch").most_common())}
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "pages_without_text_layer"}, ensure_ascii=False, indent=1))
    print("pages without text layer:", len(no_text))


if __name__ == "__main__":
    main()
