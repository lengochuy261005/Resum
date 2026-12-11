"""Ghép toàn bộ pipeline: CV -> chuẩn hoá -> YOLO -> text layer / OCR -> hậu xử lý -> dict/JSON.

Đầu ra dừng ở bước Hậu xử lý; trường `sections` là đầu vào trực tiếp cho NER chạy theo từng vùng.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from collections.abc import Sequence

import numpy as np
from PIL import Image

from .extract import assign_words, ocr_crop, text_layer_words
from .geometry import union
from .layout import LayoutDetector
from .normalize import NormalizedDocument, docx_images, load_document
from .pdf_layout import SectionParser
from .ocr import BaseOCR, create_ocr
from .postprocess import (build_lines, merge_sections, reading_order, snap_bbox,
                          strip_headers_footers)
from .schema import UNASSIGNED, Line, Page, Region, Section, Word
from .visualize import draw_regions


SKIP_OCR_LABELS = {"PHOTO", "AVATAR", "IMAGE", "LOGO"}  # empty regions of these labels are not OCR'd
SNAP_PAD = 4.0                                           # px around the words when a YOLO box is snapped


@dataclass
class PipelineConfig:
    dpi: int = 300                     # = config.RENDER_DPI (the labelled page images)
    max_pages: int = 10
    conf: float = 0.25
    iou: float = 0.5
    text_mode: str = "auto"            # auto | text_layer | ocr
    layout_mode: str = "auto"          # auto: DOCX -> luật (DocxReader), trang PDF có text layer -> luật pdf_layout,
                                       # còn lại (scan, ảnh, PDF chữ outline) YOLO | yolo: luôn YOLO
    render_text_pages: bool = True     # False: pages handled by the rules are not rendered (no picture needed)
    min_ioa: float = 0.5
    order_strategy: str = "x_first"    # x_first | y_first
    merge_same_page: bool = True
    merge_cross_page: bool = True


def subsections(s: Section) -> dict[str, str]:
    """{sub-section: text} of a merged section (EDUCATION: degree / certification / language, ...)."""
    out: dict[str, list[str]] = {}
    for ln in s.lines:
        if ln.sub:
            out.setdefault(ln.sub, []).append(ln.text)
    return {k: "\n".join(v) for k, v in out.items()}


@dataclass
class PipelineResult:
    source: str
    weights: str
    pages: list[Page]
    regions: list[Region]             # theo thứ tự đọc, UNASSIGNED ở cuối mỗi trang
    sections: list[Section]
    config: PipelineConfig
    timings: dict[str, float] = field(default_factory=dict)

    # ------------------------------------------------------------------ export
    def to_dict(self, include_lines: bool = True) -> dict:
        def reg(r: Region) -> dict:
            d = {"order": r.order, "page": r.page, "label": r.label, "score": round(r.score, 4),
                 "bbox": [round(v, 1) for v in r.bbox], "det_bbox": [round(v, 1) for v in r.det_bbox],
                 "source": r.source, "text": r.text}
            if include_lines:
                d["lines"] = [{"text": line.text, "bbox": [round(v, 1) for v in line.bbox],
                               "conf": round(line.conf, 3)} for line in r.lines]
            return d

        return {
            "source": self.source,
            "model": self.weights,
            "num_pages": len(self.pages),
            "pages": [{"index": p.index, "width": p.width, "height": p.height,
                       "has_text_layer": p.has_text_layer} for p in self.pages],
            "sections": [{"id": s.id, "label": s.label, "pages": s.pages, "score": round(s.score, 4),
                          "source": s.source, "region_orders": [r.order for r in s.parts],
                          "text": s.text, "subsections": subsections(s)} for s in self.sections],
            "regions": [reg(r) for r in self.regions],
            "timings_sec": {k: round(v, 3) for k, v in self.timings.items()},
            "config": asdict(self.config),
        }

    def to_markdown(self) -> str:
        out = []
        for s in self.sections:
            pages = ", ".join(str(p + 1) for p in s.pages)
            out.append(f"### {s.id}. {s.label}  _(trang {pages}, score {s.score:.2f}, {s.source})_\n")
            out.append(s.text.replace("\n", "  \n") if s.text else "_(không có chữ)_")
            out.append("")
        un = [r for r in self.regions if r.label == UNASSIGNED and r.lines]
        if un:
            out.append("### ⚠️ Chữ không thuộc vùng nào")
            for r in un:
                out.append(f"_Trang {r.page + 1}:_  \n" + r.text.replace("\n", "  \n"))
        return "\n".join(out)

    def annotated_images(self) -> list[Image.Image]:
        def canvas(p: Page) -> np.ndarray:  # page not rendered (render_text_pages=False): white sheet
            return p.image if p.image is not None else np.full((p.height, p.width, 3), 255, np.uint8)
        return [draw_regions(canvas(p), [r for r in self.regions if r.page == p.index]) for p in self.pages]


class CVLayoutPipeline:
    def __init__(self, weights, device: str | None = None, imgsz: int = 1024,
                 ocr_engine: str = "easyocr", ocr_langs: Sequence[str] = ("vi", "en"),
                 tesseract_cmd: str | None = None, detector: LayoutDetector | None = None):
        self.detector = detector or LayoutDetector(weights, device=device, imgsz=imgsz)
        self.weights = str(weights)
        self.ocr_engine, self.ocr_langs, self.tesseract_cmd = ocr_engine, tuple(ocr_langs), tesseract_cmd
        self._ocr: BaseOCR | None = None
        self.section_parser = SectionParser()

    @property
    def ocr(self) -> BaseOCR:
        if self._ocr is None:  # khởi tạo trễ: PDF có text layer sẽ không phải load model OCR
            self._ocr = create_ocr(self.ocr_engine, self.ocr_langs, self.tesseract_cmd)
        return self._ocr

    # ------------------------------------------------------------------ steps
    @staticmethod
    def _rule_regions(tagged, page: Page) -> list[Region]:
        """Dòng liền nhau cùng nhãn của pdf_layout -> 1 Region (đã theo thứ tự đọc); điểm PDF -> pixel."""
        regions: list[Region] = []
        for (lab, _, ln), sub in tagged:
            if ln.page != page.index:
                continue
            line = Line(ln.text, tuple(v * page.zoom for v in ln.bbox), sub=sub)
            if regions and regions[-1].label == lab:
                regions[-1].lines.append(line)
                regions[-1].bbox = regions[-1].det_bbox = union([regions[-1].bbox, line.bbox])
            else:
                regions.append(Region(page=page.index, label=lab, bbox=line.bbox, score=1.0,
                                      lines=[line], source="pdf_rules"))
        return regions

    def _run_docx(self, path, cfg: PipelineConfig) -> PipelineResult:
        """DOCX: sections straight from the Word structure (styles, bold, size, tables, text boxes),
        no conversion to PDF and no YOLO. Word has no page geometry, so regions carry an empty bbox,
        page 0 and no page images."""
        t = time.perf_counter()
        regions: list[Region] = []
        tagged = self.section_parser.label_lines(path)
        for (lab, _, ln), sub in zip(tagged, self.section_parser.rules.tag_subsections(tagged), strict=True):
            line = Line(ln.text, (0.0, 0.0, 0.0, 0.0), sub=sub)
            if regions and regions[-1].label == lab:
                regions[-1].lines.append(line)
            else:
                regions.append(Region(page=0, label=lab, bbox=line.bbox, score=1.0, lines=[line],
                                      source="docx_rules"))
        for i, r in enumerate(regions):
            r.order = i
        sections = merge_sections(regions, cfg.merge_same_page, cfg.merge_cross_page)
        elapsed = time.perf_counter() - t
        timings = {"normalize": 0.0, "layout": 0.0, "extract": elapsed, "postprocess": 0.0, "total": elapsed}
        return PipelineResult(source=str(Path(path).name), weights="docx_rules", pages=[], regions=regions,
                              sections=sections, config=cfg, timings=timings)

    def _page_words(self, doc: NormalizedDocument, page: Page, cfg: PipelineConfig) -> tuple[list[Word], str]:
        if cfg.text_mode != "ocr" and page.has_text_layer and doc.pdf is not None:
            return text_layer_words(doc.pdf[page.index], page.zoom), "text_layer"
        if cfg.text_mode == "text_layer":
            return [], "none"
        return self.ocr.read(page.image), "ocr"

    def run(self, path, cfg: PipelineConfig | None = None) -> PipelineResult:
        cfg = cfg or PipelineConfig()
        is_docx = Path(path).suffix.lower() == ".docx"
        if cfg.layout_mode == "auto" and cfg.text_mode != "ocr" and is_docx:
            res = self._run_docx(path, cfg)
            if any(r.lines for r in res.regions):
                return res
            # no text in the Word XML -> image-only DOCX: fall through to YOLO + OCR on its pictures
        timings = {"normalize": 0.0, "layout": 0.0, "extract": 0.0, "postprocess": 0.0}

        use_rules = (cfg.layout_mode == "auto" and cfg.text_mode != "ocr" and Path(path).suffix.lower() == ".pdf")
        t = time.perf_counter()
        doc = (docx_images(path, cfg.max_pages) if is_docx and cfg.text_mode != "ocr"
               else load_document(path, dpi=cfg.dpi, max_pages=cfg.max_pages,
                                  render_text_pages=cfg.render_text_pages or not use_rules))
        timings["normalize"] = time.perf_counter() - t

        ordered: list[Region] = []
        use_rules = use_rules and doc.kind == "pdf"
        tagged = self.section_parser.label_lines(path) if use_rules else []
        tagged = list(zip(tagged, self.section_parser.rules.tag_subsections(tagged), strict=True))
        try:
            yolo_pages = [p for p in doc.pages if not (use_rules and p.has_text_layer)]
            t = time.perf_counter()  # all pages that need YOLO in one batch
            detections = dict(zip((p.index for p in yolo_pages),
                                  self.detector.detect_many([p.image for p in yolo_pages], conf=cfg.conf,
                                                            iou=cfg.iou, page_indices=[p.index for p in yolo_pages]),
                                  strict=True))
            timings["layout"] += time.perf_counter() - t
            for page in doc.pages:
                if page.index not in detections:
                    t = time.perf_counter()
                    ordered.extend(self._rule_regions(tagged, page))
                    timings["extract"] += time.perf_counter() - t
                    continue
                regions = detections[page.index]

                t = time.perf_counter()
                words, source = self._page_words(doc, page, cfg)
                leftovers = assign_words(regions, words, cfg.min_ioa)
                for r in regions:
                    r.source = source
                if source == "text_layer" and cfg.text_mode == "auto":  # text page, empty region -> OCR crop
                    for r in regions:
                        if not r.words and r.label.upper() not in SKIP_OCR_LABELS:
                            r.words = ocr_crop(self.ocr, page.image, r.bbox)
                            if r.words:
                                r.source = "ocr_fallback"
                timings["extract"] += time.perf_counter() - t

                t = time.perf_counter()
                for r in regions:
                    r.lines = build_lines(r.words)
                    subs = self.section_parser.rules.subsections_for(r.label, [("", ln.text) for ln in r.lines])
                    for ln, sub in zip(r.lines, subs, strict=True):
                        ln.sub = sub
                    r.bbox = snap_bbox(r, SNAP_PAD, page.width, page.height)
                order = reading_order([r.det_bbox for r in regions], page.width, page.height,
                                      strategy=cfg.order_strategy)
                ordered.extend(regions[i] for i in order)
                if leftovers:
                    u = Region(page=page.index, label=UNASSIGNED, bbox=union(w.bbox for w in leftovers),
                               score=0.0, words=leftovers, source=source)
                    u.lines = build_lines(leftovers)
                    ordered.append(u)
                timings["postprocess"] += time.perf_counter() - t

            t = time.perf_counter()
            strip_headers_footers(ordered, {p.index: p.height for p in doc.pages})
            ordered = [r for r in ordered if r.label != UNASSIGNED or r.lines]
            for i, r in enumerate(ordered):
                r.order = i
            sections = merge_sections([r for r in ordered if r.label != UNASSIGNED],
                                      cfg.merge_same_page, cfg.merge_cross_page)
            timings["postprocess"] += time.perf_counter() - t
            pages = doc.pages
        finally:
            doc.close()

        timings["total"] = sum(timings.values())
        return PipelineResult(source=str(Path(path).name), weights=self.weights, pages=pages,
                              regions=ordered, sections=sections, config=cfg, timings=timings)
