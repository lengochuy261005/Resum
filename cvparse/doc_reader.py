"""Read the text lines of a PDF (text layer) or DOCX (word/*.xml) with font size, bold and bbox.

Both readers return list[PdfLine] in reading order, so cvparse/pdf_layout.py never needs to
know which format a line came from. Pages without a text layer are skipped (YOLO+OCR branch).
"""
from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from xml.etree import ElementTree as ET

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24
except ImportError:  # pragma: no cover
    import fitz

from .normalize import page_has_text_layer
from .postprocess import clean_line

BBox = tuple[float, float, float, float]


@dataclass
class PdfLine:
    text: str
    bbox: BBox  # PDF points; (0, 0, 0, 0) for DOCX
    size: float
    bold: bool
    page: int
    column: int = 0  # 0 single/full-width, 1 left, 2 right (set by PdfReader)


def join_spans(spans: list[dict], touch: float = 0.08) -> str:
    """Join the spans of one PDF line. Touching spans are glued without a space.

    Some exporters (TopCV, Canva) draw accented letters with a separate Type3 font, so one
    syllable comes out as several spans: "Công ty c" | "ổ" | " ph" | "ầ" | "n". Joining with
    " " gave "Công ty c ổ ph ầ n"; a space is added only when the horizontal gap between two
    spans exceeds `touch` x font size and neither side already carries whitespace.
    Over the 290 CVs, broken-syllable joins have gap/size <= 0.05, real word gaps >= 0.10.
    """
    out = spans[0]["text"]
    for prev, s in zip(spans, spans[1:]):
        gap = s["bbox"][0] - prev["bbox"][2]
        glue = gap <= touch * max(prev["size"], s["size"]) or out[-1:].isspace() or s["text"][:1].isspace()
        out += ("" if glue else " ") + s["text"]
    return out


class DocumentReader(Protocol):
    def read(self, path: str | Path) -> list[PdfLine]: ...


class PdfReader:
    """Lines of every page with a text layer; 2-column pages are read left column, then right."""

    BOLD_FLAG = 16

    def __init__(self, column_min_gap: float = 0.25) -> None:
        self.column_min_gap = column_min_gap  # column split must lie in [gap, 1 - gap] of page width

    def read(self, path: str | Path) -> list[PdfLine]:
        lines: list[PdfLine] = []
        with fitz.open(str(path)) as doc:
            for i, page in enumerate(doc):
                if page_has_text_layer(page):
                    lines += self._reading_order(self._page_lines(page, i), page.rect.width)
        return lines

    def _page_lines(self, page: fitz.Page, page_index: int) -> list[PdfLine]:
        lines, seen = [], set()
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                spans = [s for s in line["spans"] if s["text"].strip()]
                if not spans:
                    continue
                text = clean_line(join_spans(spans))
                # Canva often draws the same text twice (shadow / fake bold)
                key = (text, round(line["bbox"][0] / 3), round(line["bbox"][1] / 3))
                if not text or key in seen:
                    continue
                seen.add(key)
                bold = all(s["flags"] & self.BOLD_FLAG or "bold" in s["font"].lower() for s in spans)
                size = max(s["size"] for s in spans)
                lines.append(PdfLine(text, tuple(line["bbox"]), size, bold, page_index))
        return self._merge_same_row(lines)

    @staticmethod
    def _merge_same_row(lines: list[PdfLine], max_gap: float = 6.0) -> list[PdfLine]:
        """PDFs often split one visual line into many tiny lines; glue horizontal neighbours."""
        out: list[PdfLine] = []
        for ln in sorted(lines, key=lambda line: (round(line.bbox[1]), line.bbox[0])):
            prev = out[-1] if out else None
            if (prev and abs(prev.bbox[1] - ln.bbox[1]) < 2 and abs(prev.bbox[3] - ln.bbox[3]) < 2
                    and 0 <= ln.bbox[0] - prev.bbox[2] < max_gap):
                out[-1] = PdfLine(f"{prev.text} {ln.text}",
                                  (prev.bbox[0], min(prev.bbox[1], ln.bbox[1]), ln.bbox[2],
                                   max(prev.bbox[3], ln.bbox[3])),
                                  max(prev.size, ln.size), prev.bold and ln.bold, ln.page)
            else:
                out.append(ln)
        return out

    def _column_split(self, lines: list[PdfLine], width: float) -> float | None:
        """x of a vertical gutter crossed by the fewest lines (2-column CVs), or None."""
        lo, hi = int(width * self.column_min_gap), int(width * (1 - self.column_min_gap))
        best_x, best_cross = None, len(lines)
        for x in range(lo, hi):
            cross = sum(line.bbox[0] < x < line.bbox[2] for line in lines)
            if cross < best_cross:
                best_x, best_cross = x, cross
        if best_x is None:
            return None
        left = sum(line.bbox[2] <= best_x for line in lines)
        right = sum(line.bbox[0] >= best_x for line in lines)
        # ponytail: accept a split only if few lines cross it; per-band splits if CVs mix layouts
        if min(left, right) >= 3 and best_cross <= 0.15 * len(lines):
            return float(best_x)
        return None

    def _reading_order(self, lines: list[PdfLine], width: float) -> list[PdfLine]:
        """Full-width lines cut the page into bands; inside a band: left column, then right."""
        split = self._column_split(lines, width)
        lines = sorted(lines, key=lambda line: (line.bbox[1], line.bbox[0]))
        if split is None:
            return lines
        out, left, right = [], [], []
        for ln in lines:
            if ln.bbox[0] < split < ln.bbox[2]:  # full-width line closes the band
                out += left + right + [ln]
                left, right = [], []
            elif ln.bbox[2] <= split:
                ln.column = 1
                left.append(ln)
            else:
                ln.column = 2
                right.append(ln)
        return out + left + right


class DocxReader:
    """One line per non-empty paragraph: page headers first, then the body in document order
    (tables and text boxes included). Stdlib only; size/bold resolved from runs and styles.xml."""

    W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    MC_FALLBACK = "{http://schemas.openxmlformats.org/markup-compatibility/2006}Fallback"

    def read(self, path: str | Path) -> list[PdfLine]:
        W = self.W
        lines: list[PdfLine] = []
        with zipfile.ZipFile(path) as z:
            styles = self._styles(z)
            parts = sorted(n for n in z.namelist() if re.fullmatch(r"word/header\d*\.xml", n))
            for part in parts + ["word/document.xml"]:
                root = ET.fromstring(z.read(part))
                skip = {id(p) for fb in root.iter(self.MC_FALLBACK) for p in fb.iter(f"{W}p")}  # VML copy of text boxes
                for p in root.iter(f"{W}p"):
                    if id(p) in skip or p.find(f".//{W}txbxContent") is not None:
                        continue  # a paragraph that hosts a text box: its own text comes via the box
                    ps = p.find(f"{W}pPr/{W}pStyle")
                    psize, pbold, head = styles.get(ps.get(f"{W}val") if ps is not None else "Normal",
                                                    (0.0, False, False))
                    parts_txt, sizes, bolds = [], [], []
                    for r in p.iter(f"{W}r"):
                        t = "".join(x.text or "" for x in r.iter() if x.tag in (f"{W}t", f"{W}tab"))
                        if r.find(f"{W}tab") is not None and not t:
                            t = " "
                        if not t.strip():
                            parts_txt.append(t)
                            continue
                        sz, b = r.find(f"{W}rPr/{W}sz"), r.find(f"{W}rPr/{W}b")
                        sizes.append(float(sz.get(f"{W}val")) / 2 if sz is not None else psize)
                        bolds.append(b.get(f"{W}val", "1") not in ("0", "false", "off") if b is not None else pbold)
                        parts_txt.append(t)
                    text = clean_line("".join(parts_txt))
                    if text:
                        lines.append(PdfLine(text, (0.0, 0.0, 0.0, 0.0), max(sizes, default=psize) + (2 if head else 0),
                                             head or (bool(bolds) and all(bolds)), 0))
        return lines

    @classmethod
    def _styles(cls, z: zipfile.ZipFile) -> dict[str, tuple[float, bool, bool]]:
        """styleId -> (size pt, bold, is_heading), following basedOn."""
        W = cls.W
        if "word/styles.xml" not in z.namelist():
            return {}
        raw = {}
        for st in ET.fromstring(z.read("word/styles.xml")).iter(f"{W}style"):
            sid = st.get(f"{W}styleId")
            sz, b = st.find(f"{W}rPr/{W}sz"), st.find(f"{W}rPr/{W}b")
            based = st.find(f"{W}basedOn")
            name = (st.find(f"{W}name").get(f"{W}val") if st.find(f"{W}name") is not None else sid) or ""
            raw[sid] = (float(sz.get(f"{W}val")) / 2 if sz is not None else None,
                        None if b is None else b.get(f"{W}val", "1") not in ("0", "false", "off"),
                        name.lower().startswith(("heading", "title")),
                        based.get(f"{W}val") if based is not None else None)

        def resolve(sid, depth=0):
            size, bold, head, base = raw.get(sid, (None, None, False, None))
            if base and depth < 10 and (size is None or bold is None):
                bs, bb, bh = resolve(base, depth + 1)
                size, bold, head = size or bs, bold if bold is not None else bb, head or bh
            return size or 0.0, bool(bold), head
        return {sid: resolve(sid) for sid in raw}


def _selfcheck() -> None:
    sp = lambda t, x0, x1, size=10.0: {"text": t, "bbox": (x0, 0, x1, 10), "size": size}  # noqa: E731
    # one syllable drawn with two fonts: touching spans are glued
    assert join_spans([sp("Công ty c", 41.3, 87.9), sp("ổ", 87.8, 94.0), sp(" ph", 93.8, 109.7),
                       sp("ầ", 109.5, 116.0), sp("n", 116.3, 120.0)]) == "Công ty cổ phần"
    # a visible gap between two words keeps the space (130 pt name, gap 0.11 x size)
    assert join_spans([sp("Thu", 57.5, 285.1, 130), sp("Lan", 299.6, 548.7, 130)]) == "Thu Lan"
    assert join_spans([sp("Email:", 0, 30), sp("a@b.vn", 35, 70)]) == "Email: a@b.vn"
    print("doc_reader selfcheck OK")


if __name__ == "__main__":
    _selfcheck()
