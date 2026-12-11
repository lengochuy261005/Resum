"""Direct PDF/DOCX branch: section detection from the document structure, no rendering, no YOLO.

Lines come from cvparse/doc_reader.py with font size / bold / bbox. A line is a section
heading when it looks like one (short, larger/bold/UPPER) AND matches the bilingual
keyword dictionary in sections.yaml (exact or fuzzy, Ngo, Two-Phase CV).
In a 2-column page the right column restarts as HEADER until its first heading, because
the name / job title usually sits there above the sections.
HEADER text (before the first heading) is split line by line into the YOLO classes
NAME / JOB_TITLE / CONTACT / SUMMARY, so every section_label is one of config.CLASS_NAMES.

Output follows CLAUDE.md:
    [{section_label, heading_text, subsection, text, source: "pdf"|"docx", page, bbox}]
    subsection: degree / certification / language inside EDUCATION, work / project inside EXPERIENCE
    (sections.yaml `subsections`), "" for the other labels
    bbox in PDF points; None for DOCX (no layout without rendering)

    parser = SectionParser()              # rules from sections.yaml
    parser.parse("data/raw/cv/CV_1.pdf")           # sections
    parser.label_lines("data/raw/cv/CV_1.pdf")     # (label, heading, line) per body line

CLI:
    python -m cvparse.pdf_layout data/raw/cv --out outputs/sections/pdf_sections.jsonl --ls-tasks outputs/ner/ner_tasks.json
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass, replace
from itertools import groupby
from pathlib import Path
from typing import NamedTuple

import yaml

from .doc_reader import DocumentReader, DocxReader, PdfLine, PdfReader
from .regex_fields import find_fields

DEFAULT_CONFIG = Path(__file__).with_name("sections.yaml")
HEADER = "HEADER"
CONNECTORS = {"va", "and", "cua", "toi", "my"}


def fold(text: str) -> str:
    """'Học Vấn & Chứng chỉ' -> 'hoc van chung chi' (for keyword matching only)."""
    s = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn").lower()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s).split())


def letter_spaced(text: str) -> bool:
    """'K I N H  N G H I Ệ M' style headings."""
    toks = text.split()
    return len(toks) > 2 and sum(len(w) <= 2 for w in toks) > len(toks) / 2


def is_contact_only(text: str) -> bool:
    fields = [f for f in find_fields(text) if f[0] != "DATE"]
    return bool(fields) and sum(len(f[3]) for f in fields) >= 0.8 * len(text.replace(" ", ""))


def pairs(d: dict) -> tuple[tuple[str, str], ...]:
    """{sub: [keywords]} (sections.yaml) -> ((folded keyword, sub), ...)."""
    return tuple((fold(k), sub) for sub, kws in d.items() for k in kws)


class TaggedLine(NamedTuple):
    label: str
    heading: str
    line: PdfLine


@dataclass(frozen=True)
class SectionRules:
    """Thresholds and keyword dictionary of sections.yaml (keywords already folded)."""

    max_words: int
    size_margin: float
    fuzzy_ratio: float
    column_min_gap: float
    job_title_max_words: int
    summary_min_words: int
    contact_keywords: tuple[str, ...]
    keywords: tuple[tuple[str, str], ...]  # (folded keyword, label)
    # label -> (default sub-section, heading keywords ((kw, sub), ...), inline keywords ((kw, sub), ...))
    subsections: tuple[tuple[str, tuple], ...] = ()

    @classmethod
    def from_yaml(cls, path: Path = DEFAULT_CONFIG) -> SectionRules:
        with open(path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        h, hd = cfg["heading"], cfg["header"]
        return cls(h["max_words"], h["size_margin"], h["fuzzy_ratio"], h["column_min_gap"],
                   hd["job_title_max_words"], hd["summary_min_words"], tuple(hd["contact_keywords"]),
                   tuple((fold(k), label) for label, kws in cfg["labels"].items() for k in kws),
                   tuple((label, (s["default"], pairs(s["headings"]), pairs(s.get("inline") or {})))
                         for label, s in (cfg.get("subsections") or {}).items()))

    def subsections_for(self, label: str, lines: list[tuple[str, str]]) -> list[str]:
        """(heading, text) of the consecutive lines of one section -> sub-section of each line.

        A heading that matches a sub-section keyword (rules branch: the line's heading; YOLO/OCR
        branch: a short line inside the region) switches the sub-section until the next heading.
        Lines of the default sub-section that contain an unambiguous inline keyword (IELTS, TOEIC...)
        get that sub-section on their own. Labels without sub-sections -> "".
        """
        spec = dict(self.subsections).get(label)
        if spec is None:
            return [""] * len(lines)
        default, heads, inline = spec
        sub_rules = replace(self, keywords=heads)  # same exact / combined / fuzzy matching as headings
        out, cur, last = [], default, None
        for head, text in lines:
            if head != last:
                cur, last = (sub_rules.match_label(head) or default) if head else cur, head
            if len(text.split()) <= self.max_words and (sub := sub_rules.match_label(text)):
                cur = sub
            t = f" {fold(text)} "
            out.append(next((s for k, s in inline if f" {k} " in t), cur) if cur == default else cur)
        return out

    def tag_subsections(self, tagged: list[TaggedLine]) -> list[str]:
        """Sub-section of every line returned by SectionParser.label_lines."""
        return [s for lab, grp in groupby(tagged, key=lambda t: t.label)
                for s in self.subsections_for(lab, [(t.heading, t.line.text) for t in grp])]

    def match_label(self, text: str) -> str | None:
        t = fold(text)
        if not t:
            return None
        if letter_spaced(t):  # glue it back and compare without spaces
            compact = t.replace(" ", "")
            for k, label in self.keywords:
                if k.replace(" ", "") == compact:
                    return label
        # Combined heading: label of the keyword that starts earliest, longest keyword on ties.
        hits = [(f" {t} ".find(f" {k} "), -len(k), k, label) for k, label in self.keywords if f" {k} " in f" {t} "]
        if hits:
            covered = set().union(*(k.split() for _, _, k, _ in hits)) | CONNECTORS
            # "Kỹ năng liên quan" ok (starts with keyword); "Cao đẳng Ngoại ngữ" is a degree, not LANGUAGE
            starts = min(hits)[0] == 0 and len(t.split()) <= len(min(hits)[2].split()) + 2
            if starts or set(t.split()) <= covered:
                return min(hits)[3]
            return None
        best = max(self.keywords, key=lambda kw: difflib.SequenceMatcher(None, t, kw[0]).ratio())
        return best[1] if difflib.SequenceMatcher(None, t, best[0]).ratio() >= self.fuzzy_ratio else None


class SectionParser:
    """Labels every line of a PDF/DOCX with a YOLO class, then groups lines into sections."""

    def __init__(self, rules: SectionRules | None = None) -> None:
        self.rules = rules or SectionRules.from_yaml()
        self.readers: dict[str, DocumentReader] = {"pdf": PdfReader(self.rules.column_min_gap),
                                                   "docx": DocxReader()}

    @staticmethod
    def source(path: str | Path) -> str:
        return "docx" if Path(path).suffix.lower() == ".docx" else "pdf"

    # ------------------------------------------------------------------ public
    def label_lines(self, path: str | Path) -> list[TaggedLine]:
        """(section_label, heading_text, line) for every body line of one PDF or DOCX."""
        source = self.source(path)
        lines = self.readers[source].read(path)
        if not lines:
            return []
        headings = self._find_headings(lines)
        if source == "pdf":
            lines, headings = self._side_headings(lines, headings)
        name = self._name_key(lines, headings)

        # right column restarts as HEADER only above the page's first heading (name / title area)
        top_heading: dict[int, float] = {}
        for i in headings:
            top_heading[lines[i].page] = min(top_heading.get(lines[i].page, float("inf")), lines[i].bbox[1])

        # label every body line; heading lines only switch the label
        tagged: list[TaggedLine] = []
        label, heading, prev, prev_ln = HEADER, "", "", None
        for i, ln in enumerate(lines):
            if (ln.column == 2 and (i == 0 or lines[i - 1].column != 2) and i not in headings
                    and ln.bbox[1] < top_heading.get(ln.page, float("inf"))):
                label, heading, prev = HEADER, "", ""
            if i in headings:
                label, heading = headings[i], ln.text
                continue
            if name and fold(ln.text) == name:
                # the name opens the header block wherever it sits (e.g. right column next to,
                # or left column below, the LANGUAGE section); job title / contact follow it
                label, heading, prev = HEADER, "", ""
            lab = self._header_label(ln, prev, prev_ln, name) if label == HEADER else label
            if lab not in ("CONTACT", "REFERENCE") and is_contact_only(ln.text):
                lab = "CONTACT"  # e.g. an email in a footer strip under EXPERIENCE
            prev, prev_ln = lab, ln
            tagged.append(TaggedLine(lab, heading if label != HEADER else "", ln))
        return tagged

    def parse(self, path: str | Path) -> list[dict]:
        """Sections of one PDF or DOCX, labelled with the YOLO class names."""
        source = self.source(path)
        # consecutive lines with the same label/heading/page form one entry
        sections: list[dict] = []
        tagged = self.label_lines(path)
        for (lab, head, ln), sub in zip(tagged, self.rules.tag_subsections(tagged), strict=True):
            last = sections[-1] if sections else None
            key = (lab, head, sub, ln.page)
            if last and (last["section_label"], last["heading_text"], last["subsection"], last["page"]) == key:
                last["_lines"].append(ln)
            else:
                sections.append({"section_label": lab, "heading_text": head, "subsection": sub,
                                 "source": source, "page": ln.page, "_lines": [ln]})
        for sec in sections:
            part = sec.pop("_lines")
            sec["text"] = "\n".join(line.text for line in part)
            sec["bbox"] = self._union(part) if source == "pdf" else None
        return sections

    # ------------------------------------------------------------------ headings
    def _looks_like_heading(self, ln: PdfLine, body_size: float) -> bool:
        words = ln.text.split()
        n_words = 1 + ln.text.count("  ") if letter_spaced(ln.text) else len(words)
        if not words or n_words > self.rules.max_words or ln.text.rstrip().endswith((".", ",", ";")):
            return False
        letters = [c for c in ln.text if c.isalpha()]
        return bool(letters) and (ln.size > body_size + self.rules.size_margin or ln.bold or ln.text.isupper())

    @staticmethod
    def _style(ln: PdfLine) -> tuple[int, bool, bool]:
        return round(ln.size), ln.bold, ln.text.isupper()

    def _find_headings(self, lines: list[PdfLine]) -> dict[int, str]:
        """index in `lines` -> section label."""
        sizes = Counter()
        for ln in lines:
            sizes[round(ln.size, 1)] += len(ln.text)
        body = sizes.most_common(1)[0][0] if sizes else 0.0
        cands = [i for i, ln in enumerate(lines) if self._looks_like_heading(ln, body)]
        found = {i: lab for i in cands if (lab := self.rules.match_label(lines[i].text))}
        # Headings of one CV usually share a style. When they do, a partial match with a one-off
        # style ("NGÔN NGỮ ANH" as a degree line) is dropped; an exact keyword is always kept.
        styles = Counter(self._style(lines[i]) for i in found)
        shared = max(styles.values(), default=0) >= 2
        exact = {k for k, _ in self.rules.keywords}
        # ponytail: unknown headings stay inside the previous section; style propagation to an
        # OTHER label was tried and lowered val accuracy (false headings)
        kept = {i: lab for i, lab in found.items()
                if not shared or styles[self._style(lines[i])] >= 2 or fold(lines[i].text) in exact}
        if shared:
            # long heading in the shared style that starts with a keyword ("KINH NGHIỆM VÀ CHƯƠNG TRÌNH")
            head_style = styles.most_common(1)[0][0]
            for i in cands:
                t = f"{fold(lines[i].text)} "
                if i not in kept and self._style(lines[i]) == head_style:
                    kept |= {i: lab for k, lab in self.rules.keywords if t.startswith(f"{k} ")}
        # a heading text repeated in one CV is a sub-heading ("THÀNH TÍCH" under each job): drop it
        # ponytail: also drops a real heading repeated on page 2; keep the first one if that shows up
        repeats = Counter(fold(lines[i].text) for i in kept)
        return {i: lab for i, lab in kept.items() if repeats[fold(lines[i].text)] == 1}

    @staticmethod
    def _side_headings(lines: list[PdfLine], headings: dict[int, str]) -> tuple[list[PdfLine], dict[int, str]]:
        """Pages whose left column holds (mostly) headings only: headings sit beside their content,
        so read the page row by row instead of column by column."""
        out, new_heads = [], {}
        for page in sorted({ln.page for ln in lines}):
            idx = [i for i, ln in enumerate(lines) if ln.page == page]
            left = [i for i in idx if lines[i].column == 1]
            n_head = sum(i in headings for i in left)
            if n_head >= 2 and n_head >= 0.4 * len(left):
                # heading continuation lines ("KINH NGHIỆM" / "LÀM VIỆC") are lifted with their heading
                idx.sort(key=lambda i: (lines[i].bbox[1] - (6 if lines[i].column == 1 else 0), lines[i].bbox[0]))
                for i in idx:
                    lines[i].column = 0
            for i in idx:
                if i in headings:
                    new_heads[len(out)] = headings[i]
                out.append(lines[i])
        return out, new_heads

    # ------------------------------------------------------------------ header split
    @staticmethod
    def _name_key(lines: list[PdfLine], headings: dict[int, str]) -> str:
        """Folded text of the CV owner's name: the largest short, digit-free line on the first page."""
        cands = [ln for i, ln in enumerate(lines)
                 if i not in headings and ln.page == lines[0].page and len(ln.text.split()) <= 6
                 and not any(c.isdigit() for c in ln.text) and not find_fields(ln.text)]
        return fold(max(cands, key=lambda ln: ln.size).text) if cands else ""

    def _header_label(self, ln: PdfLine, prev: str, prev_ln: PdfLine | None, name: str) -> str:
        """YOLO class of one line that sits before any section heading."""
        t = fold(ln.text)
        if t and t == name:
            return "NAME"
        if (any(f[0] != "DATE" for f in find_fields(ln.text)) or "@" in ln.text
                or any(t.startswith(k) for k in self.rules.contact_keywords)):
            return "CONTACT"
        if prev in ("NAME", "JOB_TITLE") and (round(ln.size), ln.bold) == (round(prev_ln.size), prev_ln.bold):
            return prev  # name / job title wrapped onto a second line
        words = len(ln.text.split())
        if prev == "NAME" and words <= self.rules.job_title_max_words:
            return "JOB_TITLE"
        if prev == "SUMMARY" or (words >= self.rules.summary_min_words and not any(c.isdigit() for c in ln.text)):
            return "SUMMARY"
        # ponytail: any other short header line (city, birthday without keyword) counts as CONTACT
        return "CONTACT"

    @staticmethod
    def _union(lines: list[PdfLine]) -> list[float]:
        return [round(min(line.bbox[0] for line in lines), 1), round(min(line.bbox[1] for line in lines), 1),
                round(max(line.bbox[2] for line in lines), 1), round(max(line.bbox[3] for line in lines), 1)]


# ----------------------------------------------------------------------------- CLI
def to_ls_task(cv: str, secs: list[dict]) -> dict:
    """One Label Studio task per CV: section texts joined by blank lines, each section
    pre-annotated as a `section` span so wrong ones can be fixed in the UI (see ner/label_config.xml)."""
    text, spans = "", []
    for s in secs:
        if not s["text"].strip():
            continue
        if text:
            text += "\n\n"
        spans.append([len(text), len(text) + len(s["text"]), s["section_label"]])
        text += s["text"]
    result = [{"from_name": "section", "to_name": "text", "type": "labels",
               "value": {"start": a, "end": b, "text": text[a:b], "labels": [lab]}} for a, b, lab in spans]
    return {"data": {"cv": cv, "text": text, "sections": spans},
            "predictions": [{"model_version": "pdf_layout", "result": result}]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path, help="PDF/DOCX file or folder")
    ap.add_argument("--out", type=Path, required=True, help="JSONL, one line per CV")
    ap.add_argument("--ls-tasks", type=Path, help="also write Label Studio NER tasks (1 task per CV)")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = ap.parse_args()

    parser = SectionParser(SectionRules.from_yaml(args.config))
    docs = (sorted(p for p in args.input.iterdir() if p.suffix.lower() in (".pdf", ".docx"))
            if args.input.is_dir() else [args.input])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tasks, failed = [], []
    tmp = args.out.with_name(args.out.name + ".tmp")  # the old --out file survives a crash mid-run
    with open(tmp, "w", encoding="utf-8") as f:
        for doc in docs:
            try:
                secs = parser.parse(doc)
            except Exception as e:  # noqa: BLE001 - broken / password PDF: skip it, keep the batch going
                failed.append(doc.name)
                print(f"[LỖI] {doc.name}: {type(e).__name__}: {e}")
                continue
            f.write(json.dumps({"cv": doc.stem, "sections": secs}, ensure_ascii=False) + "\n")
            tasks.append(to_ls_task(doc.stem, secs))
            print(f"{doc.name}: " + ", ".join(s["section_label"] for s in secs))
    os.replace(tmp, args.out)
    if failed:
        print(f"{len(failed)} file lỗi: {', '.join(failed)}")
    if args.ls_tasks:
        args.ls_tasks.write_text(json.dumps(tasks, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{len(tasks)} NER tasks -> {args.ls_tasks}")


def _selfcheck() -> None:
    parser = SectionParser()
    match = parser.rules.match_label
    assert fold("Học Vấn & Chứng chỉ") == "hoc van chung chi"
    assert match("HỌC VẤN & CHỨNG CHỈ") == "EDUCATION"
    assert match("Kinh nghiệm làm việc") == "EXPERIENCE"
    assert match("Experiance") == "EXPERIENCE"  # misspelled
    assert match("Kỹ năng liên quan") == "SKILLS"
    assert match("Cao đẳng Ngoại ngữ") is None
    assert match("Dự án Thiết kế Thương hiệu Mới") is None
    assert match("Nguyễn Văn A") is None
    assert match("K I N H N G H I ỆM L À M V I ỆC") == "EXPERIENCE"

    def ln(t: str, size: float = 10.0, bold: bool = False) -> PdfLine:
        return PdfLine(t, (0, 0, 0, 0), size, bold, 0)

    name = fold("Nguyễn Văn An")
    assert parser._header_label(ln("Nguyễn Văn An", 24, True), "", None, name) == "NAME"
    assert parser._header_label(ln("Kỹ sư phần mềm", 14), "NAME", ln("x", 24, True), name) == "JOB_TITLE"
    assert parser._header_label(ln("Email: a@b.vn"), "JOB_TITLE", ln("x", 14), name) == "CONTACT"
    assert parser._header_label(ln("Tôi là kỹ sư có năm năm kinh nghiệm"), "CONTACT", ln("x"), name) == "SUMMARY"
    print("pdf_layout selfcheck OK")


if __name__ == "__main__":
    _selfcheck() if len(sys.argv) == 1 else main()
