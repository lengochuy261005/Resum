"""Weak NER pre-labels from keyword rules (ner/weak_rules.yaml), so annotators fix spans instead of drawing them.

    python -m ner.weak_label --cv-dir data/raw/cv --out outputs/ner_weak/ner_tasks_prelabeled.json      # re-parse sections, then label
    python -m ner.weak_label --tasks outputs/ner/ner_tasks.json --out outputs/ner_weak/ner_tasks_prelabeled.json   # reuse old tasks
    python -m ner.weak_label                                                         # selfcheck

Output = Label Studio tasks (ner/label_config.xml): `section` spans + `label` spans in one prediction with
model_version "weak_label". Rules only fire inside sections where the entity type is expected
(`sections` in the YAML), spans are trimmed to whole words without dates or punctuation at the edges.
These labels are NOT gold data: they are only meant to speed up manual annotation.
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import yaml

from cvparse.regex_fields import PATTERNS, find_fields

DEFAULT_RULES = Path(__file__).with_name("weak_rules.yaml")
MODEL_VERSION = "weak_label"
_DATE = re.compile(PATTERNS["DATE"])
_EDGE = " \t\n.,:;|/\\-–—()[]•●▪*+~&\"'"
_RATING = re.compile(r"^[\d\s.,/%★☆●○\-–]+$|^\d+(?:[.,]\d)?\s*/\s*\d+$")
_BULLET = re.compile(r"^\s*(?:[-•●▪*+✓➢►]|\d+[.)])\s*")
_LINE = re.compile(r"[^\n]+")


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def _starts(seg: str, heads: list[str]) -> str | None:
    """Longest head that `seg` starts with as whole words (case-insensitive)."""
    low = seg.lower()
    for h in heads:
        if low.startswith(h) and (len(low) == len(h) or not low[len(h)].isalnum()):
            return h
    return None


class WeakLabeler:
    def __init__(self, rules_path: Path = DEFAULT_RULES) -> None:
        from cvparse.structure import SKILLS

        r = yaml.safe_load(Path(rules_path).read_text(encoding="utf-8"))
        self.allowed = {typ: set(secs) for typ, secs in r["sections"].items()}
        self.lim = r["limits"]
        by_len = lambda xs: sorted((_nfc(x).lower() for x in xs), key=len, reverse=True)  # noqa: E731
        self.title_heads = by_len(r["job_title_heads"])
        self.title_prefixes = by_len(r["job_title_prefixes"])
        self.org_heads, self.org_tails = by_len(r["org_heads"]), by_len(r["org_tails"])
        self.school_heads, self.degree_heads = by_len(r["school_heads"]), by_len(r["degree_heads"])
        self.major_prefixes = by_len(r["major_prefixes"])
        self.address_prefixes = by_len(r["address_prefixes"])
        self.school_prefixes = by_len(r["school_prefixes"])
        self.person_stop = {_nfc(x).lower() for x in r["person_stop"]}
        # "xã hội" (society) is not an address; whole-word match so "phố" does not hit "phối"
        self.address_re = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(w.strip()) for w in by_len(r["address_words"]))
                                     + r")(?!\w)(?!\s+hội)", re.I)
        self.skill_stop = {_nfc(x).lower() for x in r["skill_stop"]}
        self.cert_res = [re.compile(p, re.I) for p in r["cert_patterns"]]
        self.sep = re.compile("|".join(re.escape(s) for s in sorted(r["separators"], key=len, reverse=True)))
        aliases = {a for als in {**SKILLS, **r["skill_aliases"]}.values() for a in als}
        # short aliases ("ai", "ps", "js") are too ambiguous in running text; SKILLS lines still catch them
        aliases = sorted((a for a in aliases if len(a) >= 3 or not a.isalpha()), key=len, reverse=True)
        self.skill_re = re.compile(r"(?<![\w#+])(?:" + "|".join(re.escape(a) for a in aliases) + r")(?![\w#+])", re.I)

    # ------------------------------------------------------------------ span helpers
    @staticmethod
    def _trim(text: str, s: int, e: int) -> tuple[int, int]:
        """Strip punctuation, bullets and leading/trailing dates until stable."""
        while True:
            s0, e0 = s, e
            while s < e and text[s] in _EDGE:
                s += 1
            while e > s and text[e - 1] in _EDGE:
                e -= 1
            if m := _DATE.match(text, s, e):
                s = m.end()
            seg = text[s:e]
            for m in _DATE.finditer(seg):
                if m.end() == len(seg) and m.start() > 0:
                    e = s + m.start()
            if (s, e) == (s0, e0):
                return s, e

    def _segments(self, text: str, s: int, e: int, extra: str = "") -> list[tuple[int, int]]:
        """Split text[s:e] on separators (plus `extra` chars), each piece trimmed."""
        sep = re.compile(self.sep.pattern + ("|" + "|".join(map(re.escape, extra)) if extra else ""))
        out, a = [], s
        for m in list(sep.finditer(text, s, e)) + [None]:
            b = m.start() if m else e
            ts, te = self._trim(text, a, b)
            if ts < te:
                out.append((ts, te))
            a = m.end() if m else e
        return out

    # ------------------------------------------------------------------ main
    def label(self, text: str, sections: list) -> list[tuple[int, int, str]]:
        """sections: [(start, end, section_label)] over text -> [(start, end, entity_type)], non-overlapping."""
        text = _nfc(text)
        spans: list[tuple[int, int, str]] = []

        def add(s: int, e: int, typ: str, sec: str, max_words: int = 99) -> bool:
            s, e = self._trim(text, s, e)
            seg = text[s:e]
            if (s >= e or sec not in self.allowed[typ] or not re.search(r"[^\W\d_]", seg)
                    or len(seg.split()) > max_words or any(s < b and a < e for a, b, _ in spans)):
                return False
            spans.append((s, e, typ))
            return True

        for ss, se, sec in sections:
            if sec == "NAME":
                body = text[ss:se].strip()
                typ = "JOB_TITLE" if _starts(body, self.title_heads) else "PERSON"
                words = body.split()
                is_name = (len(words) >= 2 and all(w[0].isupper() for w in words)
                           and " ".join(words).lower() not in self.person_stop)
                if not re.search(r"[\d@]", body) and (typ == "JOB_TITLE" or is_name):
                    add(ss, se, typ, "JOB_TITLE" if typ == "JOB_TITLE" else sec, self.lim["person_max_words"])
                continue
            for m in _LINE.finditer(text, ss, se):
                self._line(text, m.start(), m.end(), sec, add)
            for rx in self.cert_res:                              # certificates anywhere in allowed sections
                for m in rx.finditer(text, ss, se):
                    add(m.start(), m.end(), "CERT", sec, self.lim["cert_max_words"])
            if sec != "SKILLS":                                   # SKILLS lines are handled per line
                for m in self.skill_re.finditer(text, ss, se):
                    add(m.start(), m.end(), "SKILL", sec)
        return sorted(spans)

    predict = label  # same interface as ner.predict.NerPredictor

    def _line(self, text: str, ls: int, le: int, sec: str, add) -> None:
        line = text[ls:le]
        low = line.lower().strip()
        bullet = bool(_BULLET.match(line))
        sentence = line.rstrip().endswith(".") or len(line.split()) > 14

        if sec == "JOB_TITLE":   # wrapped summary lines often leak in here: skip lowercase continuations
            if (not re.search(r"[\d@]", line) and line.strip()[:1].isupper()
                    and line.strip().lower() not in self.person_stop):
                add(ls, le, "JOB_TITLE", sec, self.lim["title_max_words"])
            return
        # "Label: value" lines
        if ":" in line:
            key, val_start = low.split(":", 1)[0].strip(), ls + line.index(":") + 1
            key = _BULLET.sub("", key)
            if key in self.title_prefixes:
                add(val_start, le, "JOB_TITLE", sec, self.lim["title_max_words"])
                return
            if key in self.major_prefixes:
                add(val_start, le, "MAJOR", sec, 10)
                return
            if key in self.school_prefixes:
                add(val_start, self._cut(text, val_start, le), "SCHOOL", sec, 14)
                return
            if key in self.address_prefixes:
                add(val_start, le, "ADDRESS", sec, 30)
                return
        for s, e in self._segments(text, ls, le):
            seg = text[s:e]
            if _starts(seg, self.school_heads):
                if add(s, self._cut(text, s, e), "SCHOOL", sec, 14):
                    continue
            if h := _starts(seg, self.degree_heads):
                if add(s, s + len(h), "DEGREE", sec):
                    rest = re.sub(r"^\s*(?:ngành|chuyên ngành|in|of|về)\s+", "", seg[len(h):], flags=re.I)
                    if rest.strip().lower() not in self.major_prefixes:
                        add(e - len(rest), self._cut(text, e - len(rest), e), "MAJOR", sec, 8)
                    continue
            if _starts(seg, self.org_heads) or any(seg.lower().endswith(t) for t in self.org_tails):
                if not bullet and add(s, self._cut(text, s, e), "ORG", sec, 10):
                    continue
            if not (bullet or sentence) and _starts(seg, self.title_heads) and " và " not in seg.lower():
                if add(s, e, "JOB_TITLE", sec, self.lim["title_max_words"]):
                    continue
            if sec == "SKILLS":
                self._skill_items(text, s, e, sec, add)
        if sec in self.allowed["ADDRESS"] and "@" not in line and "http" not in low and "www" not in low and not sentence:
            hits = {m.group().lower() for m in self.address_re.finditer(line)}
            # a house number + one address word, or two address words ("quận 3, thành phố Hồ Chí Minh")
            if len(hits) >= 2 or (hits and re.match(r"\s*(?:số\s*)?\d", low)) or (hits and len(line.split()) <= 4):
                add(ls, le, "ADDRESS", sec, 25)

    @staticmethod
    def _cut(text: str, s: int, e: int) -> int:
        """End of the entity name: stop at ',' or ':' ("Đại học X, Tiếng Anh thương mại")."""
        m = re.search(r"\s*[,:]", text[s:e])
        return s + m.start() if m else e

    def _skill_items(self, text: str, s: int, e: int, sec: str, add) -> None:
        for a, b in self._segments(text, s, e, extra=",:"):
            item = re.sub(r"[\s\d.,/%]+$", "", text[a:b])      # "KỸ NĂNG PHÂN TÍCH 2" -> drop rating
            b = a + len(item)
            low = item.lower()
            if (not item or low in self.skill_stop or _RATING.match(item) or re.search(r"\bgpa\b|điểm|@", low)
                    or (item[0].islower() and not self.skill_re.fullmatch(item))):   # wrapped-line fragment
                continue
            add(a, b, "SKILL", sec, self.lim["skill_max_words"])


# ----------------------------------------------------------------------------- Label Studio I/O
def to_prediction(text: str, sections: list, spans: list) -> dict:
    def reg(name, s, e, lab):
        return {"from_name": name, "to_name": "text", "type": "labels",
                "value": {"start": s, "end": e, "text": text[s:e], "labels": [lab]}}
    result = [reg("section", s, e, lab) for s, e, lab in sections] + [reg("label", s, e, t) for s, e, t in spans]
    return {"model_version": MODEL_VERSION, "result": result}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--cv-dir", type=Path, help="parse PDF/DOCX with cvparse.pdf_layout first")
    src.add_argument("--tasks", type=Path, help="existing tasks (data.text + data.sections)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    args = ap.parse_args()

    if args.tasks:
        tasks = [{"data": t["data"]} for t in json.loads(args.tasks.read_text(encoding="utf-8"))]
    else:
        from cvparse.pdf_layout import SectionParser, to_ls_task
        parser, cv_dir = SectionParser(), args.cv_dir or Path("data/raw/cv")
        docs = sorted((p for p in cv_dir.iterdir() if p.suffix.lower() in (".pdf", ".docx")),
                      key=lambda p: (len(p.stem), p.stem))
        tasks = [{"data": to_ls_task(p.stem, parser.parse(p))["data"]} for p in docs]

    labeler, counts, per_cv = WeakLabeler(args.rules), Counter(), []
    for t in tasks:
        d = t["data"]
        d["text"] = _nfc(d["text"])
        spans = labeler.label(d["text"], d["sections"])
        t["predictions"] = [to_prediction(d["text"], d["sections"], spans)]
        counts.update(typ for *_, typ in spans)
        per_cv.append(len(spans))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(tasks, ensure_ascii=False, indent=1), encoding="utf-8")
    stats = {"tasks": len(tasks), "spans": sum(counts.values()), "by_type": dict(counts.most_common()),
             "cv_without_spans": sum(n == 0 for n in per_cv), "rules": str(args.rules)}
    args.out.with_suffix(".stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    print(f"-> {args.out}")


def _selfcheck() -> None:
    text = ("NGUYỄN VĂN AN\n\nKỸ SƯ PHẦN MỀM\n\n"
            "Địa chỉ: 12 Đường Lê Lợi, Quận 1, TP. Hồ Chí Minh\nEmail: an@x.vn\n\n"
            "Kỹ sư Thiết kế Hệ thống | 2027-2030\nCông ty VietMind\n- Quản lý nhân lực và phụ trách 1 line.\n"
            "Dùng Docker và Python hằng ngày\n\n"
            "Trường Cao đẳng Đông Hà | 2026-2030\nCử nhân Công nghệ thông tin\nGPA: 3.8\n\n"
            "Python, ReactJS\nLàm việc nhóm\n8/10\n\nIELTS 7.5\nChứng chỉ Quản trị nhà hàng")
    blocks, secs, pos = text.split("\n\n"), [], 0
    labs = ["NAME", "JOB_TITLE", "CONTACT", "EXPERIENCE", "EDUCATION", "SKILLS", "CERTIFICATION"]
    for b, lab in zip(blocks, labs):
        secs.append((pos, pos + len(b), lab))
        pos += len(b) + 2
    got = {(text[s:e], t) for s, e, t in WeakLabeler().label(text, secs)}
    want = {("NGUYỄN VĂN AN", "PERSON"), ("KỸ SƯ PHẦN MỀM", "JOB_TITLE"),
            ("12 Đường Lê Lợi, Quận 1, TP. Hồ Chí Minh", "ADDRESS"), ("Kỹ sư Thiết kế Hệ thống", "JOB_TITLE"),
            ("Công ty VietMind", "ORG"), ("Docker", "SKILL"), ("Python", "SKILL"),
            ("Trường Cao đẳng Đông Hà", "SCHOOL"), ("Cử nhân", "DEGREE"), ("Công nghệ thông tin", "MAJOR"),
            ("ReactJS", "SKILL"), ("Làm việc nhóm", "SKILL"), ("IELTS 7.5", "CERT"),
            ("Chứng chỉ Quản trị nhà hàng", "CERT")}
    assert want <= got, f"missing {want - got}"
    assert not any(t == "JOB_TITLE" and v.startswith("Quản lý nhân lực") for v, t in got), got
    assert not any(v in ("8/10", "GPA") for v, _ in got), got
    print("weak_label selfcheck OK:", len(got), "spans")


if __name__ == "__main__":
    import sys
    main() if len(sys.argv) > 1 else _selfcheck()
