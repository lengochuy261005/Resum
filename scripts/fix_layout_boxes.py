"""Fix the YOLO layout boxes of config.DATASET_DIR and write a NEW dataset (the source is never touched).

Automatic fixes, decided from the PDF text layer (same line / word projection as training/layout_lines.py):
  expand_to_line   a text line owned by a box sticks out of it (words cut by the box edge) -> grow the box
  heading_move     a section heading sits at the bottom of the previous section's box while the lines
                   below it belong to its own section -> cut it out of the old box, grow the new box up
  heading_attach   a heading line with no box right above a box of its own class -> grow that box up
A grown box is kept only if it does not run further into a box of another class.

Hand fixes, from a review of the rendered pages (scripts/layout_fixes_manual.yaml), applied afterwards:
  {cv, page, op: relabel, at: [x, y], to: CLASS}   smallest box holding point (x, y) gets class CLASS
  {cv, page, op: delete,  at: [x, y]}
  {cv, page, op: add,     cls: CLASS, box: [x1, y1, x2, y2]}
  {cv, page, op: set,     at: [x, y], box: [x1, y1, x2, y2]}
(coordinates normalized to the page, origin top-left)

    python scripts/fix_layout_boxes.py --out data/processed/yolo/v4          # + outputs/layout_audit/<date>/changes.tsv
    python scripts/fix_layout_boxes.py --selfcheck
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
from datetime import date
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from config import CLASS_NAMES, DATASET_DIR  # noqa: E402
from cvparse.pdf_layout import SectionParser  # noqa: E402
from training.layout_lines import build_doc, split_cvs  # noqa: E402
from audit_layout_boxes import area, inter, read_boxes  # noqa: E402

PAD = 0.003       # margin added around text when a box is grown (normalized page units)
NEAR = 0.04       # max gap between an unboxed heading and the box below it


def owner(boxes: list[list], x: float, y: float, cls: str | None = None) -> int | None:
    """Index of the smallest box (of class cls, if given) holding point (x, y)."""
    hits = [i for i, (c, *b) in enumerate(boxes)
            if b[0] <= x <= b[2] and b[1] <= y <= b[3] and (cls is None or c == cls)]
    return min(hits, key=lambda i: area(boxes[i][1:]), default=None)


def foreign_overlap(boxes: list[list], i: int, b: list) -> float:
    return sum(inter(b, o[1:]) for j, o in enumerate(boxes) if j != i and o[0] != boxes[i][0])


def try_grow(boxes: list[list], i: int, target: tuple) -> bool:
    """Grow box i to also cover target (x1, y1, x2, y2) unless that pushes it into another class's box."""
    old = boxes[i][1:]
    new = [min(old[0], target[0] - PAD), min(old[1], target[1] - PAD),
           max(old[2], target[2] + PAD), max(old[3], target[3] + PAD)]
    new = [min(max(v, 0.0), 1.0) for v in new]
    if new == old or foreign_overlap(boxes, i, new) > foreign_overlap(boxes, i, old) + 1e-6:
        return False
    boxes[i][1:] = new
    return True


def page_lines(doc, page: int) -> list[tuple]:
    """(line, normalized bbox) of one page, reading order, empty / symbol-only lines dropped."""
    W, H = doc.page_size[page]
    return [(ln, (ln.bbox[0] / W, ln.bbox[1] / H, ln.bbox[2] / W, ln.bbox[3] / H))
            for ln in doc.lines if ln.page == page and sum(ch.isalnum() for ch in ln.text) >= 2]


def centre(b) -> tuple:
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def fix_page(doc, page: int, boxes: list[list]) -> list[tuple]:
    """Apply the automatic fixes in place; returns (fix, class, text) of every change."""
    changes = []
    lines = page_lines(doc, page)
    # heading_move / heading_attach first: they decide which box a heading line belongs to
    for k, (ln, lb) in enumerate(lines):
        want = ln.dict_label
        # NAME / JOB_TITLE lines are header text ("Thực tập sinh Marketing" matches the keyword "thuc tap")
        if not (want and ln.looks_heading) or ln.gt in (want, "NAME", "JOB_TITLE") or want not in CLASS_NAMES:
            continue
        below = [(x, b) for x, b in lines[k + 1:k + 6] if x.column == ln.column and x.gt][:3]
        if not below or sum(x.gt == want for x, _ in below) * 2 <= len(below):
            continue  # the lines under it are not of its class: a label question, left for review
        cx, cy = centre(lb)
        tgt = owner(boxes, *centre(below[0][1]), want)
        if tgt is None:
            continue
        src = owner(boxes, cx, cy)
        if src is not None and boxes[src][0] != want:
            # only when the heading is the last line of the old box: cut the box just above it
            rest = [b for x, b in lines if x is not ln and owner(boxes, *centre(b)) == src]
            if any(b[1] >= lb[1] for b in rest):
                continue
            boxes[src][4] = lb[1] - PAD / 2
            fix = "heading_move"
        else:
            fix = "heading_attach"
            if boxes[tgt][2] - lb[3] > NEAR:
                continue
        old = list(boxes[tgt][1:])
        boxes[tgt][1:] = [min(old[0], lb[0] - PAD), min(old[1], lb[1] - PAD), max(old[2], lb[2] + PAD), old[3]]
        changes.append((fix, f"{ln.gt}->{want}", ln.text))
    # expand_to_line: lines that stick out of the box that owns their centre
    for ln, lb in lines:
        i = owner(boxes, *centre(lb))
        if i is None:
            continue
        b = boxes[i][1:]
        sticks = lb[0] < b[0] - 0.002 or lb[2] > b[2] + 0.002 or lb[1] < b[1] - 0.002 or lb[3] > b[3] + 0.002
        if sticks and try_grow(boxes, i, lb):
            changes.append(("expand_to_line", boxes[i][0], ln.text))
    return changes


def apply_manual(boxes: list[list], edit: dict) -> str:
    op = edit["op"]
    if op == "add":
        boxes.append([edit["cls"], *edit["box"]])
        return f"add {edit['cls']}"
    i = owner(boxes, *edit["at"])
    if i is None:
        raise SystemExit(f"manual edit matches no box: {edit}")
    if op == "relabel":
        old, boxes[i][0] = boxes[i][0], edit["to"]
        return f"relabel {old}->{edit['to']}"
    if op == "delete":
        return f"delete {boxes.pop(i)[0]}"
    if op == "set":
        boxes[i][1:] = list(edit["box"])
        return f"set {boxes[i][0]}"
    raise SystemExit(f"unknown op {op}")


def write_labels(path: Path, boxes: list[list]) -> None:
    rows = []
    for c, x1, y1, x2, y2 in boxes:
        x1, y1, x2, y2 = (min(max(v, 0.0), 1.0) for v in (x1, y1, x2, y2))
        rows.append(f"{CLASS_NAMES.index(c)} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}")
    path.write_text("\n".join(rows) + ("\n" if rows else ""))


def link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)  # same drive: no extra disk space
    except OSError:
        shutil.copy2(src, dst)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=DATASET_DIR)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "processed" / "yolo" / "v4")
    ap.add_argument("--manual", type=Path, default=ROOT / "scripts" / "layout_fixes_manual.yaml")
    ap.add_argument("--log", type=Path, default=ROOT / "outputs" / "layout_audit" / date.today().isoformat())
    ap.add_argument("--no-auto", action="store_true", help="hand fixes only")
    ap.add_argument("--selfcheck", action="store_true")
    args = ap.parse_args()
    if args.selfcheck:
        return selfcheck()
    if args.out.resolve() == args.src.resolve():
        raise SystemExit("--out must differ from --src (the source dataset is never overwritten)")
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; remove it or pick another --out")
    manual = {}
    if args.manual.exists():
        for e in yaml.safe_load(args.manual.read_text(encoding="utf-8")) or []:
            manual.setdefault((e["cv"], int(e["page"])), []).append(e)
    parser = SectionParser()
    log = []
    for f in ("classes.txt", "split.json"):
        args.out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.src / f, args.out / f)
    (args.out / "data.yaml").write_text((args.src / "data.yaml").read_text(encoding="utf-8").replace(
        str(args.src), str(args.out.resolve())), encoding="utf-8")
    used = set()
    for split in ("train", "val", "test"):
        (args.out / "images" / split).mkdir(parents=True)
        (args.out / "labels" / split).mkdir(parents=True)
        for img in (args.src / "images" / split).iterdir():
            link_or_copy(img, args.out / "images" / split / img.name)
        src_dir = args.src / "labels" / split
        for cv in split_cvs(split):
            doc = None if args.no_auto else build_doc(parser, cv, src_dir)
            for lab in sorted(src_dir.glob(f"{cv}_page_*.txt")):
                page = int(lab.stem.rsplit("_", 1)[1])
                boxes = read_boxes(lab)
                if doc is not None and page - 1 in doc.page_size and doc._words[page - 1]:
                    for fix, c, t in fix_page(doc, page - 1, boxes):
                        log.append([split, cv, page, fix, c, t[:120]])
                for e in manual.get((cv, page), []):
                    log.append([split, cv, page, "manual", apply_manual(boxes, e), e.get("note", "")])
                    used.add((cv, page))
                write_labels(args.out / "labels" / split / lab.name, boxes)
    missing = set(manual) - used
    if missing:
        raise SystemExit(f"manual edits for pages not in the dataset: {sorted(missing)}")
    args.log.mkdir(parents=True, exist_ok=True)
    with (args.log / "changes.tsv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["split", "cv", "page", "fix", "class", "text_or_note"])
        w.writerows(log)
    from collections import Counter
    print(Counter(r[3] for r in log), "->", args.out, "| log", args.log / "changes.tsv")


def selfcheck() -> None:
    boxes = [["EXPERIENCE", 0.1, 0.1, 0.5, 0.3], ["SKILLS", 0.1, 0.32, 0.5, 0.5]]
    assert owner(boxes, 0.2, 0.2) == 0 and owner(boxes, 0.2, 0.31) is None
    assert try_grow(boxes, 0, (0.1, 0.1, 0.55, 0.12)) and boxes[0][3] > 0.55  # grow right: fine
    assert not try_grow(boxes, 0, (0.1, 0.28, 0.5, 0.4))                      # would eat SKILLS: refused
    b = [["NAME", 0.1, 0.1, 0.2, 0.2]]
    assert apply_manual(b, {"op": "relabel", "at": [0.15, 0.15], "to": "JOB_TITLE"}) and b[0][0] == "JOB_TITLE"
    print("selfcheck ok")


if __name__ == "__main__":
    main()
