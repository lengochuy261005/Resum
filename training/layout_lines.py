"""Line-level dataset for the direct-PDF layout experiments (rules vs classifier vs YOLO).

Every text line of a PDF page (from cvparse.doc_reader.PdfReader, headings included) gets:
  - rule:  label from cvparse.pdf_layout.SectionParser (a heading line takes its section label)
  - gt:    YOLO ground-truth class, by majority vote of its words; each word takes the class of
           the smallest GT box holding its centre (same convention as training/eval_pdf_rules.py).
           None when no word of the line lies in a GT box (line skipped in scoring).
  - feats: hand-crafted layout / typography / lexicon features (see line_features).

    from training.layout_lines import load_split
    docs = load_split("val")          # list[Doc], one per CV, lines in reading order
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import CLASS_NAMES, DATASET_DIR  # noqa: E402
from cvparse.pdf_layout import SectionParser, fold, letter_spaced  # noqa: E402
from cvparse.regex_fields import find_fields  # noqa: E402

LABELS = CLASS_NAMES  # 11 merged classes; "NONE" = no prediction
L2I = {c: i for i, c in enumerate(LABELS)}


@dataclass
class Line:
    text: str
    bbox: tuple
    size: float
    bold: bool
    page: int
    column: int
    rule: str
    is_heading: bool
    dict_label: str | None      # keyword-dictionary match of the text (no style filter)
    looks_heading: bool         # typography test of the rule parser
    is_name: bool
    gt: str | None = None
    gt_words: list = field(default_factory=list)  # GT label of every word in the line


@dataclass
class Doc:
    cv: str
    lines: list[Line]
    page_size: dict             # page -> (W, H)
    body_size: float
    labelled_pages: set         # pages with YOLO GT


def _gt_boxes(lab_file: Path, W: float, H: float) -> list:
    boxes = []
    for row in lab_file.read_text().split("\n"):
        if row.strip():
            c, x, y, w, h = map(float, row.split())
            boxes.append((w * h, CLASS_NAMES[int(c)], ((x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H)))
    return sorted(boxes)


def inside(x, y, b, pad=0.0):
    return b[0] - pad <= x <= b[2] + pad and b[1] - pad <= y <= b[3] + pad


def box_label(cx, cy, boxes):
    """Class of the smallest box (boxes sorted by area) holding the point, else None."""
    return next((lab for _, lab, b in boxes if inside(cx, cy, b)), None)


def rule_lines(parser: SectionParser, pdf: Path) -> tuple[list[Line], float]:
    """All lines of a PDF in the parser's reading order, with the rule label (headings included)."""
    reader = parser.readers["pdf"]
    lines = reader.read(pdf)
    if not lines:
        return [], 0.0
    headings = parser._find_headings(lines)
    lines, headings = parser._side_headings(lines, headings)
    name = parser._name_key(lines, headings)
    sizes = Counter()
    for ln in lines:
        sizes[round(ln.size, 1)] += len(ln.text)
    body = sizes.most_common(1)[0][0]
    # body-line labels from the public API, matched back by (page, bbox, text)
    tagged = defaultdict(list)
    for lab, _, ln in parser.label_lines(pdf):
        tagged[(ln.page, tuple(round(v, 1) for v in ln.bbox), ln.text)].append(lab)
    out, last = [], "HEADER"
    for i, ln in enumerate(lines):
        key = (ln.page, tuple(round(v, 1) for v in ln.bbox), ln.text)
        if i in headings:
            lab = last = headings[i]
        else:
            lab = tagged[key].pop(0) if tagged[key] else last
        out.append(Line(ln.text, ln.bbox, ln.size, ln.bold, ln.page, ln.column, lab, i in headings,
                        parser.rules.match_label(ln.text), parser._looks_like_heading(ln, body),
                        bool(name) and fold(ln.text) == name))
    return out, body


def attach_gt(doc: Doc, label_dir: Path) -> None:
    for lab_file in label_dir.glob(f"{doc.cv}_page_*.txt"):
        page = int(re.search(r"_page_(\d+)", lab_file.stem).group(1)) - 1
        if page not in doc.page_size:
            continue
        W, H = doc.page_size[page]
        boxes = _gt_boxes(lab_file, W, H)
        doc.labelled_pages.add(page)
        assign_words(doc, page, boxes, "gt")


def assign_words(doc: Doc, page: int, boxes: list, attr: str) -> dict:
    """Vote word-level box labels into line labels; attr 'gt' fills Line.gt / gt_words,
    otherwise returns {line index: label or 'NONE'}."""
    page_lines = [(i, ln) for i, ln in enumerate(doc.lines) if ln.page == page]
    votes: dict[int, list] = defaultdict(list)
    for w in doc._words[page]:
        cx, cy = (w[0] + w[2]) / 2, (w[1] + w[3]) / 2
        hit = next((i for i, ln in page_lines if inside(cx, cy, ln.bbox, 1.0)), None)
        if hit is not None:
            votes[hit].append(box_label(cx, cy, boxes))
    out = {}
    for i, ln in page_lines:
        v = votes.get(i)
        if not v:  # no word matched: fall back to the line centre
            v = [box_label((ln.bbox[0] + ln.bbox[2]) / 2, (ln.bbox[1] + ln.bbox[3]) / 2, boxes)]
        if attr == "gt":
            ln.gt_words = [x for x in v if x is not None]
            ln.gt = Counter(ln.gt_words).most_common(1)[0][0] if ln.gt_words else None
        else:
            known = [x for x in v if x is not None]
            out[i] = Counter(known).most_common(1)[0][0] if known else "NONE"
    return out


def build_doc(parser: SectionParser, cv: str, label_dir: Path | None) -> Doc | None:
    pdf = ROOT / "data" / "raw" / "cv" / f"{cv}.pdf"
    if not pdf.exists():
        return None
    lines, body = rule_lines(parser, pdf)
    with fitz.open(pdf) as d:
        sizes = {i: (p.rect.width, p.rect.height) for i, p in enumerate(d)}
        words = {i: p.get_text("words") for i, p in enumerate(d)}
    doc = Doc(cv, lines, sizes, body, set())
    doc._words = words
    if label_dir is not None:
        attach_gt(doc, label_dir)
    return doc


def split_cvs(split: str) -> list[str]:
    """CV stems ("CV_12") of a split, from data/processed/yolo/v1/split.json."""
    data = json.loads((DATASET_DIR / "split.json").read_text(encoding="utf-8"))
    return sorted({c.upper() for c in data["cv"][split]}, key=lambda s: int(s.split("_")[1]))


def load_split(split: str, parser: SectionParser | None = None) -> list[Doc]:
    parser = parser or SectionParser()
    label_dir = DATASET_DIR / "labels" / split
    docs = [build_doc(parser, cv, label_dir) for cv in split_cvs(split)]
    return [d for d in docs if d and d.lines]


# ----------------------------------------------------------------------------- features
FIELD_TYPES = ("EMAIL", "URL", "PHONE", "DATE")
N_PAGE = 3


def _base(ln: Line, doc: Doc, idx: int, n: int, last_dict: str | None, since: int) -> list[float]:
    W, H = doc.page_size[ln.page]
    x0, y0, x1, y1 = ln.bbox
    words = ln.text.split()
    letters = [c for c in ln.text if c.isalpha()]
    upper = sum(c.isupper() for c in letters) / max(len(letters), 1)
    fields = {f[0] for f in find_fields(ln.text)}
    f = [ln.size / max(doc.body_size, 1), ln.size - doc.body_size, float(ln.bold), upper, float(ln.text.isupper()),
         np.log1p(len(words)), np.log1p(len(ln.text)), float(ln.text.rstrip().endswith((".", ",", ";"))),
         sum(c.isdigit() for c in ln.text) / max(len(ln.text), 1), float(letter_spaced(ln.text)),
         float("@" in ln.text), float(ln.text.rstrip().endswith(":")),
         x0 / W, y0 / H, x1 / W, y1 / H, (x1 - x0) / W, (y1 - y0) / H,
         float(ln.page == 0), idx / max(n - 1, 1), float(ln.looks_heading), float(ln.is_name),
         np.log1p(since)]
    f += [float(ln.column == c) for c in (0, 1, 2)]
    f += [float(min(ln.page, N_PAGE - 1) == p) for p in range(N_PAGE)]
    f += [float(t in fields) for t in FIELD_TYPES]
    f += [float(ln.dict_label == c) for c in LABELS] + [float(ln.dict_label is None)]
    f += [float(ln.dict_label == c and ln.looks_heading) for c in LABELS]
    f += [float(last_dict == c) for c in LABELS] + [float(last_dict is None)]
    return f


def _rule(ln: Line) -> list[float]:
    return [float(ln.rule == c) for c in LABELS] + [float(ln.is_heading)]


def doc_features(doc: Doc, use_rule: bool, context: int = 1) -> np.ndarray:
    """(n_lines, d) feature matrix; `context` neighbours on each side are concatenated,
    plus normalised vertical gaps to them."""
    n = len(doc.lines)
    base, last, since = [], None, 0
    for i, ln in enumerate(doc.lines):
        # most recent heading-looking dictionary match above (causal; independent of the rule parser)
        if ln.dict_label and ln.looks_heading:
            last, since = ln.dict_label, 0
        else:
            since += 1
        row = _base(ln, doc, i, n, last, since)
        if use_rule:
            row += _rule(ln)
        base.append(row)
    base = np.asarray(base, dtype=np.float32)
    d = base.shape[1]
    parts = [base]
    for k in range(1, context + 1):
        for s in (-k, k):
            sh = np.zeros_like(base)
            gap = np.zeros((n, 2), np.float32)  # [exists, vertical gap / page height]
            for i in range(n):
                j = i + s
                if 0 <= j < n:
                    sh[i] = base[j]
                    a, b = doc.lines[i], doc.lines[j]
                    gap[i] = (1.0, (a.bbox[1] - b.bbox[3] if s < 0 else b.bbox[1] - a.bbox[3])
                              / doc.page_size[a.page][1] if a.page == b.page else 1.0)
            parts += [sh, gap]
    assert all(p.shape[0] == n for p in parts) and base.shape[1] == d
    return np.concatenate(parts, axis=1)
