"""Stage 4 - one structured JSON record per CV from section text, regex fields and NER spans.

    python -m cvparse.structure data/raw/cv --out outputs/records.jsonl                                # no NER yet
    python -m cvparse.structure data/raw/cv --out outputs/records.jsonl --ckpt experiments/ner/phobert_crf/best.pt
    python -m cvparse.structure data/raw/cv --out outputs/records/records.jsonl --md-dir outputs/markdown  # + one .md per CV
    python -m cvparse.structure data/raw/cv/CV_259.pdf scans/ --out outputs/records/x.jsonl             # PDF, DOCX and images
    python -m cvparse.structure                                                           # selfcheck

Routing (CLAUDE.md): PDF with a text layer and DOCX -> rules on the document structure
(cvparse.pdf_layout); images and PDF/DOCX without text -> YOLO + OCR (cvparse.pipeline).
The NER checkpoint defaults to config.NER_WEIGHTS when it exists.

Skills are mapped to one canonical name (exact alias, then difflib fuzzy match); date ranges
become YYYY-MM; experience_years = union of the date ranges found in EXPERIENCE sections.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import unicodedata
from datetime import date
from pathlib import Path

from .regex_fields import find_fields

# canonical name -> aliases (lowercase). Unknown skills are kept as written.
SKILLS = {
    "JavaScript": ["js", "javascript", "java script"],
    "TypeScript": ["ts", "typescript"],
    "Python": ["python", "py"],
    "Java": ["java"],
    "C++": ["c++", "cpp"],
    "C#": ["c#", "csharp", "c sharp"],
    "SQL": ["sql"],
    "ReactJS": ["react", "reactjs", "react.js", "react js"],
    "Node.js": ["node", "nodejs", "node.js", "node js"],
    "Machine Learning": ["ml", "machine learning", "học máy"],
    "Microsoft Excel": ["excel", "ms excel", "microsoft excel"],
    "Microsoft Office": ["office", "ms office", "microsoft office", "tin học văn phòng"],
    "Photoshop": ["photoshop", "ps", "adobe photoshop"],
}
_ALIAS = {a: canon for canon, aliases in SKILLS.items() for a in aliases}
_PRESENT = re.compile(r"(?i)nay|hiện|present|now")
_MONTH_YEAR = re.compile(r"(\d{1,2})\s*(?:/|năm)\s*((?:19|20)\d{2})")
_YEAR = re.compile(r"(?:19|20)\d{2}")


def normalize_skill(s: str, cutoff: float = 0.85) -> str:
    key = " ".join(s.lower().split()).strip(".,;:-")
    if key in _ALIAS:
        return _ALIAS[key]
    close = difflib.get_close_matches(key, _ALIAS, n=1, cutoff=cutoff)
    return _ALIAS[close[0]] if close else s.strip()


def _month(side: str, today: date) -> int | None:
    """Months since year 0. A year alone counts as January (2020 - 2024 = 4 years)."""
    if _PRESENT.search(side):
        return today.year * 12 + today.month - 1
    if m := _MONTH_YEAR.search(side):
        return int(m[2]) * 12 + min(max(int(m[1]), 1), 12) - 1
    if m := _YEAR.search(side):
        return int(m[0]) * 12
    return None


def parse_range(s: str, today: date) -> tuple[int, int] | None:
    sides = re.split(r"\s*[-–—~]\s*", s, maxsplit=1)
    if len(sides) != 2:
        return None  # a single date is not a period
    b = _month(sides[1], today)
    if b is not None and re.fullmatch(r"\s*(\d{1,2})\s*", sides[0]):  # "06 - 12/2024": month takes the end year
        a = (b // 12) * 12 + min(max(int(sides[0]), 1), 12) - 1
    else:
        a = _month(sides[0], today)
    return (a, b) if a is not None and b is not None and a <= b else None


def _ym(m: int) -> str:
    return f"{m // 12:04d}-{m % 12 + 1:02d}"


def total_years(ranges: list[tuple[int, int]]) -> float:
    """Overlapping jobs are counted once."""
    months, end = 0, None
    for a, b in sorted(ranges):
        if end is None or a > end:
            months += b - a
            end = b
        elif b > end:
            months += b - end
            end = b
    return round(months / 12, 1)


GENERIC_TITLES = {"ly lich ca nhan", "so yeu ly lich", "curriculum vitae", "cv", "resume", "ho so ca nhan",
                  "thong tin ca nhan", "personal information"}


def strip_accents(s: str) -> str:
    s = unicodedata.normalize("NFD", s.replace("đ", "d").replace("Đ", "D"))
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def to_record(text: str, sections: list, ner_spans: list, today: date | None = None) -> dict:
    """sections: [(start, end, label)] over text; ner_spans: [(start, end, type)] from ner.predict."""
    today = today or date.today()
    fields = find_fields(text)
    contacts: dict[str, list[str]] = {}
    for lab, _, _, val in fields:
        if lab != "DATE" and val not in contacts.setdefault(lab.lower(), []):
            contacts[lab.lower()].append(val)

    out_secs, exp_ranges = [], []
    for s, e, label in sections:
        ents: dict[str, list[str]] = {}
        for a, b, typ in ner_spans:
            if s <= a and b <= e:
                v = " ".join(text[a:b].split())  # collapse line breaks inside a span
                v = normalize_skill(v) if typ == "SKILL" else v
                if v not in ents.setdefault(typ, []):
                    ents[typ].append(v)
        periods = []
        for lab, a, b, val in fields:
            if lab == "DATE" and s <= a and b <= e and (r := parse_range(val, today)):
                periods.append({"text": val, "start": _ym(r[0]), "end": _ym(r[1])})
                if label == "EXPERIENCE":
                    exp_ranges.append(r)
        out_secs.append({"label": label, "text": text[s:e], "entities": ents, "periods": periods})

    def first(typ: str, section: str) -> str | None:
        # prefer the entity found inside its own section (NAME / JOB_TITLE), then anywhere;
        # skip document titles such as "LÝ LỊCH CÁ NHÂN" that the model sometimes tags as PERSON
        ordered = [sec for sec in out_secs if sec["label"] == section] + out_secs
        for sec in ordered:
            for v in sec["entities"].get(typ, []):
                if strip_accents(v).lower() not in GENERIC_TITLES:
                    return v
        return next((" ".join(sec["text"].split("\n")[0].split()) for sec in out_secs if sec["label"] == section), None)

    skills = list(dict.fromkeys(v for sec in out_secs for v in sec["entities"].get("SKILL", [])))
    return {"name": first("PERSON", "NAME"), "job_title": first("JOB_TITLE", "JOB_TITLE"),
            "contacts": contacts, "skills": skills,
            "experience_years": total_years(exp_ranges), "sections": out_secs}


SECTION_TITLES = {
    "NAME": "Họ tên", "JOB_TITLE": "Vị trí ứng tuyển", "CONTACT": "Thông tin liên hệ", "SUMMARY": "Giới thiệu",
    "EDUCATION": "Học vấn", "EXPERIENCE": "Kinh nghiệm làm việc", "SKILLS": "Kỹ năng",
    "CERTIFICATION": "Chứng chỉ", "PROJECT": "Dự án", "ACHIEVEMENT": "Thành tích", "LANGUAGE": "Ngoại ngữ",
    "REFERENCE": "Người tham chiếu", "OTHER": "Khác",
}


def to_markdown(record: dict) -> str:
    """Record from to_record -> Markdown: normalized fields first, then one heading per section.
    Sections with the same label are merged in reading order; NAME/JOB_TITLE live in the title."""
    def esc(v: str) -> str:
        return v.replace("|", "\\|")

    title = record.get("name") or record.get("cv") or "CV"
    out = [f"# {title}"]
    if record.get("job_title"):
        out.append(f"*{record['job_title']}*")
    rows = [(k.capitalize(), ", ".join(v)) for k, v in record.get("contacts", {}).items() if v]
    if record.get("skills"):
        rows.append(("Kỹ năng (chuẩn hóa)", ", ".join(record["skills"])))
    rows.append(("Số năm kinh nghiệm", f"{record.get('experience_years', 0)}"))
    if record.get("cv"):
        rows.append(("Tệp gốc", record["cv"]))
    out += ["", "## Thông tin chuẩn hóa", "", "| Trường | Giá trị |", "|---|---|"]
    out += [f"| {k} | {esc(v)} |" for k, v in rows]

    merged: dict[str, list[dict]] = {}
    for sec in record.get("sections", []):
        if sec["label"] not in ("NAME", "JOB_TITLE"):
            merged.setdefault(sec["label"], []).append(sec)
    for label, secs in merged.items():
        out += ["", f"## {SECTION_TITLES.get(label, label.title())}", ""]
        for sec in secs:
            for line in sec["text"].split("\n"):
                line = line.strip()
                if line:
                    out.append(f"- {line[1:].strip()}" if line[0] in "•●▪-–*+" else line + "  ")
        periods = [f"{p['start']} → {p['end']}" for sec in secs for p in sec.get("periods", [])]
        if periods:
            out += ["", f"*Mốc thời gian:* {'; '.join(periods)}"]
        ents = {}
        for sec in secs:
            for typ, vals in sec.get("entities", {}).items():
                ents.setdefault(typ, []).extend(v for v in vals if v not in ents.get(typ, []))
        if ents:
            out += ["", "*Thực thể:* " + "; ".join(f"{t}: {', '.join(v)}" for t, v in ents.items())]
    return "\n".join(out) + "\n"


DOC_EXTS = {".pdf", ".docx"}


def all_pages_have_text(path: Path, max_pages: int = 10) -> bool:
    """True when every page (up to max_pages) of a PDF has a usable text layer."""
    from .normalize import fitz, page_has_text_layer
    with fitz.open(str(path)) as doc:
        return len(doc) > 0 and all(page_has_text_layer(doc[i]) for i in range(min(len(doc), max_pages)))


class CVExtractor:
    """CV file -> structured record (sections, entities, contacts, skills, experience years).

    One object per process: the section parser, the YOLO/OCR pipeline and the NER model are
    loaded lazily and reused across files.
    """

    def __init__(self, predictor=None, yolo_weights: Path | None = None) -> None:
        from .pdf_layout import SectionParser
        self.parser = SectionParser()
        self.predictor = predictor
        self.yolo_weights = yolo_weights
        self._pipeline = None

    @property
    def pipeline(self):
        if self._pipeline is None:  # only scans need YOLO + OCR
            from config import IMGSZ, active_weights, auto_device
            from .pipeline import CVLayoutPipeline
            # same weights as cvparse.cli / the Label Studio backend (finetune.pt once a retrain made one)
            self._pipeline = CVLayoutPipeline(self.yolo_weights or active_weights(), device=auto_device(), imgsz=IMGSZ)
        return self._pipeline

    def sections(self, path: Path) -> tuple[str, list, str]:
        """-> (text, [(start, end, label)], layout source)."""
        from .pdf_layout import to_ls_task
        from .schema import UNASSIGNED
        ext = path.suffix.lower()
        # rules only when the whole document has text: a PDF with scanned pages goes through the
        # pipeline, which runs the rules on text pages and YOLO + OCR on the scanned ones
        if ext == ".docx" or (ext == ".pdf" and all_pages_have_text(path)):
            data = to_ls_task(path.name, self.parser.parse(path))["data"]
            if data["text"].strip():
                return data["text"], [tuple(s) for s in data["sections"]], ext[1:]
        # image, scanned / mixed PDF, outlined-text PDF (Canva) or image-only DOCX
        from .pipeline import PipelineConfig
        res = self.pipeline.run(path, PipelineConfig(render_text_pages=False))  # no page pictures needed
        secs = [{"text": s.text, "section_label": s.label} for s in res.sections]
        # OCR text outside every YOLO box is kept as OTHER instead of being dropped
        secs += [{"text": r.text, "section_label": "OTHER"} for r in res.regions if r.label == UNASSIGNED and r.lines]
        data = to_ls_task(path.name, secs)["data"]
        source = "pdf+yolo" if any(r.source == "pdf_rules" for r in res.regions) else "yolo"
        return data["text"], [tuple(s) for s in data["sections"]], source

    def extract(self, path: Path, keep_raw: bool = False) -> dict:
        """keep_raw: also return the section text and NER character spans (for highlighting in a UI)."""
        import time
        t0 = time.perf_counter()
        text, secs, source = self.sections(Path(path))
        t1 = time.perf_counter()
        spans = self.predictor.predict(text, secs) if self.predictor and text else []
        t2 = time.perf_counter()
        rec = {"cv": Path(path).name, "layout_source": source, **to_record(text, secs, spans)}
        rec["timings_sec"] = {"layout": round(t1 - t0, 3), "ner": round(t2 - t1, 3), "total": round(t2 - t0, 3)}
        if keep_raw:
            rec["raw"] = {"text": text, "sections": [list(x) for x in secs], "spans": [list(x) for x in spans]}
        return rec


def main() -> None:

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path, nargs="+", help="PDF/DOCX/image files or folders")
    ap.add_argument("--out", type=Path, required=True, help="JSONL, one record per CV")
    ap.add_argument("--ckpt", type=Path, help="best.pt from ner.train (default: config.NER_WEIGHTS if present)")
    ap.add_argument("--no-ner", action="store_true", help="regex fields only, no NER model")
    ap.add_argument("--md-dir", type=Path, help="also write one Markdown file per CV here")
    ap.add_argument("--weak", action="store_true",
                    help="without --ckpt: use keyword pre-labels (ner/weak_label.py) as entity spans")
    args = ap.parse_args()

    from config import NER_WEIGHTS
    from .normalize import IMAGE_EXTS  # PyMuPDF/PIL only for the CLI; to_record etc. stay light
    predictor = None
    ckpt = args.ckpt or (NER_WEIGHTS if NER_WEIGHTS.exists() and not args.weak else None)
    if ckpt and not args.no_ner:
        from ner.predict import NerPredictor
        predictor = NerPredictor(ckpt)
    elif args.weak and not args.no_ner:
        from ner.weak_label import WeakLabeler
        predictor = WeakLabeler()
    extractor = CVExtractor(predictor)
    docs = []
    for inp in args.input:
        docs += (sorted(p for p in inp.iterdir() if p.suffix.lower() in DOC_EXTS | IMAGE_EXTS)
                 if inp.is_dir() else [inp])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.md_dir:
        args.md_dir.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.name + ".tmp")  # the old --out file survives a crash mid-run
    failed = []
    with open(tmp, "w", encoding="utf-8") as f:
        for p in docs:
            try:
                rec = extractor.extract(p)
            except Exception as e:  # noqa: BLE001 - one broken file must not stop the batch
                failed.append(p.name)
                print(f"[LỖI] {p.name}: {type(e).__name__}: {e}")
                continue
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if args.md_dir:
                (args.md_dir / f"{p.stem}.md").write_text(to_markdown(rec), encoding="utf-8")
            print(f"[OK] {p.name} ({rec['layout_source']}): {len(rec['skills'])} skills, "
                  f"{rec['experience_years']} years, {rec['timings_sec']['total']:.2f}s")
    os.replace(tmp, args.out)
    print(f"{len(docs) - len(failed)}/{len(docs)} CV -> {args.out}" + (f"; lỗi: {', '.join(failed)}" if failed else ""))


def _selfcheck() -> None:
    assert normalize_skill("JS") == "JavaScript"
    assert normalize_skill("Javascrip") == "JavaScript"   # fuzzy
    assert normalize_skill("Figma") == "Figma"            # unknown kept
    today = date(2026, 10, 1)
    assert parse_range("09/2020 – 05/2022", today) == (2020 * 12 + 8, 2022 * 12 + 4)
    assert parse_range("2025", today) is None
    assert parse_range("Tháng 3 năm 2024 - Hiện tại", today) == (2024 * 12 + 2, 2026 * 12 + 9)
    assert total_years([(0, 24), (12, 36), (48, 60)]) == 4.0  # overlap counted once

    a, b = "Nguyễn Văn A\nEmail: a@b.vn", "Dev - FPT\n01/2020 - 01/2022\nABC\n2021 - 2024"
    c = "JS, Python, js"
    text = f"{a}\n\n{b}\n\n{c}"
    s1, s2 = len(a) + 2, len(a) + 2 + len(b) + 2
    secs = [(0, len(a), "NAME"), (s1, s1 + len(b), "EXPERIENCE"), (s2, len(text), "SKILLS")]
    ner = [(s2 + m.start(), s2 + m.end(), "SKILL") for m in re.finditer(r"\w+", c)]
    rec = to_record(text, secs, ner, today)
    assert rec["name"] == "Nguyễn Văn A", rec
    assert rec["contacts"] == {"email": ["a@b.vn"]}, rec
    assert rec["skills"] == ["JavaScript", "Python"], rec
    assert rec["experience_years"] == 4.0, rec  # 2020-01..2024-01, overlap once
    assert rec["sections"][1]["periods"][0] == {"text": "01/2020 - 01/2022", "start": "2020-01", "end": "2022-01"}
    md = to_markdown({"cv": "x.pdf", **rec})
    assert md.startswith("# Nguyễn Văn A") and "## Kinh nghiệm làm việc" in md and "JavaScript, Python" in md, md
    _selfcheck_routing()
    print("structure selfcheck OK")


def _selfcheck_routing() -> None:
    """CVExtractor.sections: a PDF with a scanned page goes to the pipeline, and OCR text outside
    every YOLO box is kept (as OTHER). The pipeline is faked: no YOLO / OCR model needed."""
    import tempfile
    from types import SimpleNamespace as NS

    from .normalize import fitz
    from .schema import UNASSIGNED

    class FakePipeline:
        def run(self, path, cfg=None):
            ln = lambda t: NS(text=t)  # noqa: E731
            return NS(sections=[NS(text="Nguyễn Văn An", label="NAME"), NS(text="Đại học Bách Khoa", label="EDUCATION")],
                      regions=[NS(label="NAME", lines=[ln("Nguyễn Văn An")], text="Nguyễn Văn An", source="pdf_rules"),
                               NS(label=UNASSIGNED, lines=[ln("Python, SQL")], text="Python, SQL", source="ocr")])

    with tempfile.TemporaryDirectory() as d:
        doc = fitz.open()
        doc.new_page().insert_text((50, 60), "Nguyen Van An - Email: an@x.vn - Kinh nghiem lam viec 2020 - 2024")
        scan = doc.new_page()  # page 2: a picture only, no text layer
        pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 50, 50), False)
        pix.clear_with(200)
        scan.insert_image(fitz.Rect(50, 50, 300, 300), pixmap=pix)
        pdf = Path(d, "mixed.pdf")
        doc.save(pdf)
        doc.close()
        assert not all_pages_have_text(pdf)
        ex = CVExtractor()
        ex._pipeline = FakePipeline()
        text, secs, source = ex.sections(pdf)
        assert source == "pdf+yolo", source
        assert "Đại học Bách Khoa" in text, "page-2 content must come from the pipeline"
        assert (len(text) - len("Python, SQL"), len(text), "OTHER") == secs[-1], secs
        assert text.endswith("Python, SQL"), "UNASSIGNED OCR text must not be dropped"


if __name__ == "__main__":
    import sys
    main() if len(sys.argv) > 1 else _selfcheck()
