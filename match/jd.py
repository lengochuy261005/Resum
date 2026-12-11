"""Rank CVs against a job description (JD): one score per factor, then a weighted overall score.

    python -m match.jd --jd data/external/jd_samples/jd_01_ky_su_phan_mem.txt --top 10
    python -m match.jd --jd-dir data/external/jd_samples --top 20           # every JD, writes outputs/match/<jd>.json
    python -m match.jd --jd x.txt --weights "skills=50,years=30,degree=20" --important "Python,SQL" --required SQL
    python -m match.jd                                              # selfcheck (no model download)

Factors (each in [0, 1], weights in match.yaml, editable per JD):
  skills    weighted share of the JD skills found in the CV; important / required skills weigh more,
            soft and "is a plus" skills weigh less; a missing REQUIRED skill also scales the total down
  semantic  E5 cosine between the JD and the CV profile
  years     CV years of experience against the JD minimum
  title     JD position against the CV job title (taxonomy position / industry, else word overlap)
  degree    CV degree level against the JD requirement
  language  foreign languages the JD asks for
HR input can also sit in the JD file as comment lines:
  # weights: skills=40, semantic=20, years=20, title=10, degree=5, language=5
  # important: Python, SQL          # required: Docker
CV side comes from cvparse.structure records (outputs/records/records_weak.jsonl by default). Each result
explains itself: per-factor scores, matched / missing skills, missing required skills, near-duplicate CV.
Ties are broken by: fewer missing required skills, skills factor, title factor, CV years, CV id.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import yaml

from .taxonomy import Taxonomy, boundary_re, norm, usable

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CFG = Path(__file__).with_name("match.yaml")
DEFAULT_RECORDS = ROOT / "outputs" / "records" / "records_weak.jsonl"
OUT_DIR = ROOT / "outputs" / "match"
PROFILE_SECTIONS = ("JOB_TITLE", "SUMMARY", "EXPERIENCE", "SKILLS", "PROJECT", "EDUCATION", "CERTIFICATION")
FACTORS = ("skills", "semantic", "years", "title", "degree", "language")
_WORD = re.compile(r"[^\W\d_]+")


@dataclass
class JD:
    name: str
    text: str
    title: str
    skills: list[str]            # canonical, languages excluded, implied position skills included
    min_years: float
    degree_level: int
    languages: list[str] = field(default_factory=list)
    position: str | None = None  # taxonomy position / industry key guessed from the title
    industry: str | None = None
    important: list[str] = field(default_factory=list)
    required: list[str] = field(default_factory=list)
    preferred: list[str] = field(default_factory=list)   # on an "is a plus" line
    implied: list[str] = field(default_factory=list)     # from the position, not in the JD text
    weights: dict | None = None                          # "# weights:" line, else match.yaml


@dataclass
class CVProfile:
    cv: str
    text: str            # lowercase full text, for skill lookup
    profile: str         # passage for the embedding
    skills: list[str]
    years: float
    degree_level: int
    name: str | None = None
    job_title: str | None = None
    position: str | None = None
    industry: str | None = None


@dataclass
class Match:
    cv: str
    score: float
    parts: dict
    matched: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    name: str | None = None
    job_title: str | None = None
    years: float = 0.0
    missing_required: list[str] = field(default_factory=list)
    languages: list[str] = field(default_factory=list)   # JD languages found in the CV
    position: str | None = None
    dup_of: str | None = None                            # first CV of its near-duplicate group


def find_spans(regexes: dict[str, re.Pattern], text: str) -> list[str]:
    """Canonical names found in `text`; a hit that only occurs inside a longer hit is dropped
    ("SEO" inside "viết bài chuẩn SEO", "Java" inside "java script")."""
    spans = [(m.start(), m.end(), c) for c, rx in regexes.items() for m in rx.finditer(text)]
    return sorted({c for a, b, c in spans
                   if not any(o != c and x <= a and b <= y and y - x > b - a for x, y, o in spans)})


class SkillVocab:
    """canonical skill -> lowercase surface forms; searched with word boundaries."""

    def __init__(self, records: list[dict], cfg: dict, tax: Taxonomy | None = None) -> None:
        from cvparse.structure import SKILLS
        self.tax = tax or Taxonomy()
        v = cfg["vocab"]
        stop = {norm(s) for s in v["stop"]}
        forms = {c: {f for f in fs if f not in stop} for c, fs in self.tax.forms.items()}
        owner = {f: c for c, fs in forms.items() for f in fs}
        rules_path = ROOT / "ner" / "weak_rules.yaml"
        legacy = dict(SKILLS)
        if rules_path.exists():
            legacy.update(yaml.safe_load(rules_path.read_text(encoding="utf-8"))["skill_aliases"])
        for canon, aliases in legacy.items():     # older alias tables: merged into the taxonomy skill they overlap
            fs = [f for f in map(norm, [canon, *aliases]) if usable(f) and f not in stop]
            target = canon if canon in forms else next((owner[f] for f in fs if f in owner), canon)
            for f in fs:
                if owner.setdefault(f, target) == target:
                    forms.setdefault(target, set()).add(f)
        cnt = Counter(norm(s) for r in records for s in set(r.get("skills", [])))
        for s, n in cnt.items():                  # data-driven phrases seen as a skill in several CVs
            if (n >= v["min_cv_count"] and len(s) >= v["min_chars"] and len(s.split()) <= v["max_words"]
                    and s not in stop and s not in owner and re.search(r"[^\W\d_]", s)):
                forms[s] = {s}
        self.forms = {c: fs for c, fs in forms.items() if fs}
        self._re = {c: boundary_re(f) for c, f in self.forms.items()}
        self.languages = {s.name for s in self.tax.skills.values() if s.group == "Ngoại ngữ"}

    def find(self, text: str) -> list[str]:
        return find_spans(self._re, norm(text))

    def has(self, canon: str, text_lower: str) -> bool:
        return bool(self._re[canon].search(text_lower))

    def resolve(self, names: list[str]) -> list[str]:
        """HR-typed skill names -> canonical names (exact name first, then alias lookup)."""
        low = {norm(c): c for c in self.forms}
        out = []
        for n in names:
            hit = [low[norm(n)]] if norm(n) in low else self.find(n)
            out += [h for h in hit if h not in out]
        return out

    def is_soft(self, canon: str) -> bool:
        s = self.tax.skills.get(canon)
        return bool(s and s.soft)


def degree_level(text: str, cfg: dict, lowest: bool = False) -> int:
    """Highest level named in the text (CV); lowest=True for a JD, where every level named is acceptable."""
    t = norm(text)
    found = [int(lv) for lv, kws in cfg["degree_levels"].items() if any(k in t for k in kws)]
    return (min(found) if lowest else max(found)) if found else 0


def min_years(text: str, cfg: dict) -> float:
    t = norm(text)
    vals = [float(m.group(1).replace(",", ".")) for p in cfg["years_patterns"] for m in re.finditer(p, t)]
    return min((v for v in vals if 0 < v <= 30), default=0.0)


def parse_weights(s: str) -> dict:
    """"skills=40, years=30" -> {"skills": 40.0, "years": 30.0}; unknown factor names raise."""
    out = {}
    for part in re.split(r"[,;]", s):
        if part.strip():
            k, _, val = part.partition("=")
            if k.strip() not in FACTORS:
                raise ValueError(f"unknown factor {k.strip()!r}; use one of {FACTORS}")
            out[k.strip()] = float(val)
    return out


def normalize_weights(w: dict) -> dict:
    """Missing factors count 0, negatives are clipped, the rest is rescaled to sum to 1."""
    w = {k: max(float(w.get(k, 0.0)), 0.0) for k in FACTORS}
    total = sum(w.values())
    if total <= 0:
        raise ValueError("at least one factor needs a positive weight")
    return {k: v / total for k, v in w.items()}


def parse_jd(name: str, text: str, vocab: SkillVocab, cfg: dict) -> JD:
    raw = [ln.strip() for ln in text.splitlines() if ln.strip()]
    lines = [ln for ln in raw if not ln.startswith("#")]
    directive = {m.group(1).lower(): m.group(2) for ln in raw
                 if (m := re.match(r"#\s*(weights|important|required)\s*:\s*(.+)", ln, re.I))}
    body = "\n".join(lines)
    sk = cfg["skills"]
    found = vocab.find(body)
    languages = [s for s in found if s in vocab.languages]
    skills = [s for s in found if s not in vocab.languages]

    def on_lines(patterns: list[str]) -> list[str]:
        # clause level: "Photoshop, Figma; After Effects is a plus" marks After Effects only
        clauses = [c for ln in lines for c in re.split(r"[;.]\s", ln)]
        hit = {s for c in clauses if any(p in norm(c) for p in patterns) for s in vocab.find(c)}
        return [s for s in skills if s in hit]

    required = on_lines(sk["required_patterns"])
    preferred = [s for s in on_lines(sk["preferred_patterns"]) if s not in required]
    important = [s for s in vocab.resolve(re.split(r"[,;]", directive.get("important", ""))) if s not in vocab.languages]
    required += [s for s in vocab.resolve(re.split(r"[,;]", directive.get("required", "")))
                 if s not in required and s not in vocab.languages]
    skills += [s for s in important + required if s not in skills]     # HR may add a skill the text lacks

    title = lines[0] if lines else name
    pos = vocab.tax.position_for(title)
    implied = []
    if pos and sum(not vocab.is_soft(s) for s in skills) < sk["min_jd_skills"]:
        implied = [s for s in pos.skills if s not in skills and s not in vocab.languages and s in vocab.forms]
    # degree requirement only from requirement-looking lines, not from the company blurb
    req = "\n".join(ln for ln in lines if re.search(r"(?i)tốt nghiệp|bằng|degree|bachelor|master|cử nhân|thạc sĩ", ln))
    return JD(name=name, text=body, title=title, skills=skills + implied, min_years=min_years(body, cfg),
              degree_level=degree_level(req, cfg, lowest=True), languages=languages,
              position=pos.name if pos else None, industry=pos.industry if pos else None,
              important=important, required=required, preferred=preferred, implied=implied,
              weights=parse_weights(directive["weights"]) if "weights" in directive else None)


def skill_weights(jd: JD, vocab: SkillVocab, cfg: dict) -> dict[str, float]:
    """Weight of each JD skill inside the skills factor (see match.yaml `skills`)."""
    sk, out = cfg["skills"], {}
    for s in jd.skills:
        if s in jd.important or s in jd.required:
            out[s] = sk["important_weight"]
        elif s in jd.implied:
            out[s] = sk["implied_weight"]
        elif s in jd.preferred:
            out[s] = sk["preferred_weight"]
        else:
            out[s] = sk["soft_weight"] if vocab.is_soft(s) else 1.0
    return out


def title_score(jd: JD, cv: CVProfile, cfg: dict) -> float:
    if not cv.job_title:
        return 0.0
    if jd.position and jd.position == cv.position:
        return 1.0
    stop = set(cfg["title"]["stop"])

    def terms(title: str) -> set[str]:
        w = _WORD.findall(norm(title))
        return ({f"{x} {y}" for x, y in zip(w, w[1:])} | {x for x in w if len(x) >= 5 and x.isascii()}) - stop

    a, b = terms(jd.title), terms(cv.job_title)
    overlap = len(a & b) / len(a) if a else 0.0
    same_industry = cfg["title"]["same_industry"] if jd.industry and jd.industry == cv.industry else 0.0
    return max(overlap, same_industry)


def load_profiles(records: list[dict], cfg: dict, tax: Taxonomy | None = None) -> list[CVProfile]:
    tax = tax or Taxonomy()
    out = []
    for r in records:
        secs = r.get("sections", [])
        full = "\n".join(s["text"] for s in secs)
        edu = " ".join(" ".join(s.get("entities", {}).get(t, [])) for s in secs for t in ("DEGREE", "SCHOOL")).strip()
        # header title; when it names no known position (missing, or a mis-detected line such as "XIN CHÀO"),
        # the first job title found by NER / weak labels that does (most recent job in most CVs)
        titles = [t for s in secs for t in s.get("entities", {}).get("JOB_TITLE", [])]
        title = r.get("job_title") or (titles[0] if titles else None)
        pos = next((p for p in map(tax.position_for, [r.get("job_title"), *titles]) if p), None)
        prof = [r.get("job_title") or "", "Kỹ năng: " + ", ".join(r.get("skills", []))]
        prof += [s["text"] for lab in PROFILE_SECTIONS for s in secs if s["label"] == lab]
        out.append(CVProfile(cv=r["cv"], text=norm(full), profile="\n".join(p for p in prof if p.strip()),
                             skills=r.get("skills", []), years=float(r.get("experience_years") or 0),
                             degree_level=degree_level(edu or full, cfg), name=r.get("name"), job_title=title,
                             position=pos.name if pos else None, industry=pos.industry if pos else None))
    return out


class Matcher:
    def __init__(self, records_path: Path = DEFAULT_RECORDS, cfg_path: Path = DEFAULT_CFG,
                 embedder=None, cache_dir: Path = OUT_DIR) -> None:
        self.cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
        self.records = [json.loads(ln) for ln in Path(records_path).read_text(encoding="utf-8").splitlines() if ln]
        self.tax = Taxonomy()
        self.vocab = SkillVocab(self.records, self.cfg, self.tax)
        self.cvs = load_profiles(self.records, self.cfg, self.tax)
        self.cache_dir = cache_dir
        self._emb, self._vecs, self._dups = embedder, None, None

    @property
    def emb(self):
        if self._emb is None:
            from .embed import Embedder
            self._emb = Embedder(self.cfg["embedding_model"])
        return self._emb

    def cv_vectors(self) -> np.ndarray:
        if self._vecs is None:
            from .embed import cached_encode
            self._vecs = cached_encode(self.emb, [c.cv for c in self.cvs], [c.profile for c in self.cvs],
                                       self.cache_dir / "cv_embeddings.npz")
        return self._vecs

    def duplicates(self) -> dict[str, str]:
        """cv -> first CV of its near-duplicate group (only CVs that have a near-duplicate)."""
        if self._dups is None:
            from .similar import near_duplicates
            nd = self.cfg["near_duplicate"]
            self._dups = near_duplicates([c.cv for c in self.cvs], [c.text for c in self.cvs],
                                         nd["shingle"], nd["threshold"])
        return self._dups

    def rank(self, jd: JD, top: int | None = 10, weights: dict | None = None,
             important: list[str] | None = None, required: list[str] | None = None,
             pool: set[str] | None = None, scale: dict | None = None) -> list[Match]:
        """weights / important / required override the JD file and match.yaml (HR input).
        pool: rank only these CV ids (minmax scaling of the semantic factor then uses this pool).
        scale: semantic_scale override, e.g. {"mode": "fixed", "lo": 0.78, "hi": 0.9}."""
        if important is not None or required is not None:
            imp = self.vocab.resolve(important or []) if important is not None else jd.important
            req = self.vocab.resolve(required or []) if required is not None else jd.required
            jd = replace(jd, important=imp, required=req, skills=jd.skills + [s for s in imp + req if s not in jd.skills])
        w = normalize_weights(weights or jd.weights or self.cfg["weights"])
        cvs = [c for c in self.cvs if pool is None or c.cv in pool]
        if w["semantic"] > 0 and cvs:             # no embedding model needed when HR sets semantic to 0
            keep = np.array([pool is None or c.cv in pool for c in self.cvs])
            jd_vec = self.emb.encode([jd.text], "query")[0]
            cos = self.cv_vectors()[keep] @ jd_vec
            sc = scale or self.cfg["semantic_scale"]
            lo, hi = (sc["lo"], sc["hi"]) if sc["mode"] == "fixed" else (float(cos.min()), float(cos.max()))
            sem = np.clip((cos - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
        else:
            sem = cos = np.zeros(len(cvs))
        sw = skill_weights(jd, self.vocab, self.cfg)
        total_sw = sum(sw.values())
        penalty, dups = self.cfg["skills"]["required_penalty"], self.duplicates()
        res = []
        for c, s_sem, raw in zip(cvs, sem, cos):
            matched = [k for k in jd.skills if self.vocab.has(k, c.text)]
            miss_req = [k for k in jd.required if k not in matched]
            langs = [k for k in jd.languages if self.vocab.has(k, c.text)]
            gap = jd.degree_level - c.degree_level
            parts = {
                "skills": sum(sw[k] for k in matched) / total_sw if total_sw else 0.0,
                "semantic": float(s_sem), "cosine": float(raw),
                "years": min(1.0, c.years / jd.min_years) if jd.min_years else 1.0,
                "title": title_score(jd, c, self.cfg),
                "degree": 1.0 if jd.degree_level == 0 or gap <= 0 else 0.5 if gap == 1 else 0.0,
                "language": len(langs) / len(jd.languages) if jd.languages else 1.0,
            }
            score = sum(w[k] * parts[k] for k in FACTORS)
            if jd.required:
                score *= 1.0 - penalty * len(miss_req) / len(jd.required)
            res.append(Match(c.cv, round(score, 4), {k: round(v, 3) for k, v in parts.items()}, matched,
                             [k for k in jd.skills if k not in matched], c.name, c.job_title, c.years,
                             miss_req, langs, c.position, dups.get(c.cv)))
        res.sort(key=lambda m: (-m.score, len(m.missing_required), -m.parts["skills"], -m.parts["title"],
                                -m.years, m.cv))
        return res[:top]

    def run(self, name: str, text: str, top: int = 10, **hr) -> tuple[JD, list[Match]]:
        jd = parse_jd(name, text, self.vocab, self.cfg)
        return jd, self.rank(jd, top, **hr)


def explain(m: Match, jd: JD) -> str:
    years = f"{m.years:g}/{jd.min_years:g} năm" if jd.min_years else f"{m.years:g} năm"
    out = (f"khớp {len(m.matched)}/{len(jd.skills)} kỹ năng ({', '.join(m.matched) or '-'}); "
           f"thiếu: {', '.join(m.missing) or '-'}; kinh nghiệm {years}")
    if m.missing_required:
        out += f"; THIẾU BẮT BUỘC: {', '.join(m.missing_required)}"
    if m.dup_of and m.dup_of != m.cv:
        out += f"; gần trùng {m.dup_of}"
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--jd", type=Path)
    src.add_argument("--jd-dir", type=Path)
    ap.add_argument("--records", type=Path, default=DEFAULT_RECORDS)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--weights", type=parse_weights, help='HR weights, e.g. "skills=40,semantic=20,years=20,title=10,degree=5,language=5"')
    ap.add_argument("--important", help="comma-separated skills HR marks as important")
    ap.add_argument("--required", help="comma-separated skills a CV must have")
    args = ap.parse_args()

    matcher = Matcher(args.records, cache_dir=args.out)
    jds = sorted(args.jd_dir.glob("*.txt")) if args.jd_dir else [args.jd]
    hr = {"weights": args.weights,
          "important": args.important.split(",") if args.important else None,
          "required": args.required.split(",") if args.required else None}
    args.out.mkdir(parents=True, exist_ok=True)
    for p in jds:
        jd, top = matcher.run(p.stem, p.read_text(encoding="utf-8"), args.top, **hr)
        w = normalize_weights(args.weights or jd.weights or matcher.cfg["weights"])
        print(f"\n=== {p.name}: {jd.title}  [{jd.position or 'chưa rõ vị trí'}]\n"
              f"    kỹ năng JD: {', '.join(jd.skills) or '-'} | ngoại ngữ: {', '.join(jd.languages) or '-'} | "
              f"tối thiểu {jd.min_years:g} năm | bậc học {jd.degree_level}\n"
              f"    trọng số: {', '.join(f'{k} {v:.0%}' for k, v in w.items())}")
        for i, m in enumerate(top, 1):
            title = " ".join((m.job_title or "").split())[:30]
            print(f"{i:2d}. {m.cv:<12} {m.score:.3f}  {title:<30} {explain(m, jd)}")
        (args.out / f"{p.stem}.json").write_text(json.dumps(
            {"jd": jd.__dict__, "weights": w, "skill_weights": skill_weights(jd, matcher.vocab, matcher.cfg),
             "config": matcher.cfg, "results": [m.__dict__ for m in top]},
            ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n-> {args.out}")


def _selfcheck() -> None:
    class FakeEmb:  # bag-of-words vectors: no model download in the selfcheck
        name = "fake"

        def encode(self, texts, kind="passage"):
            vocab = ["python", "django", "marketing", "seo", "nhân sự"]
            v = np.array([[t.lower().count(w) for w in vocab] for t in texts], np.float32) + 1e-3
            return v / np.linalg.norm(v, axis=1, keepdims=True)

    import tempfile
    recs = [
        {"cv": "A.pdf", "name": "A", "job_title": "Python Developer", "skills": ["Python", "Docker"],
         "experience_years": 3.0, "sections": [{"label": "EDUCATION", "text": "Đại học Bách khoa", "entities": {}},
                                              {"label": "SKILLS", "text": "Python, Django, Docker, tiếng Anh", "entities": {}}]},
        {"cv": "B.pdf", "name": "B", "job_title": "Marketing", "skills": ["SEO"], "experience_years": 1.0,
         "sections": [{"label": "SKILLS", "text": "SEO, Facebook Ads, Canva", "entities": {}}]},
        {"cv": "C.pdf", "name": "C", "job_title": "Lập trình viên", "skills": ["Python"], "experience_years": 3.0,
         "sections": [{"label": "EDUCATION", "text": "Đại học Bách khoa", "entities": {}},
                      {"label": "SKILLS", "text": "Python, Django, giao tiếp", "entities": {}}]},
    ]
    text = ("Lập trình viên Python\nYêu cầu: Python, Django, Docker, 2 năm kinh nghiệm, giao tiếp tốt\n"
            "Tốt nghiệp cao đẳng/đại học CNTT\nTiếng Anh đọc hiểu tài liệu\nBiết Kubernetes là lợi thế")
    with tempfile.TemporaryDirectory() as d:
        rp = Path(d) / "r.jsonl"
        rp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs), encoding="utf-8")
        m = Matcher(rp, embedder=FakeEmb(), cache_dir=Path(d))
        jd, top = m.run("t", text, top=3)
        assert {"Python", "Docker", "Django", "Kubernetes", "Giao tiếp"} <= set(jd.skills), jd.skills
        assert jd.languages == ["Tiếng Anh"] and jd.preferred == ["Kubernetes"], jd
        assert jd.min_years == 2.0 and jd.degree_level == 2 and jd.industry == "it", jd
        sw = skill_weights(jd, m.vocab, m.cfg)
        assert sw["Python"] == 1.0 and sw["Giao tiếp"] == 0.5 and sw["Kubernetes"] == 0.5, sw
        a, c, b = top
        assert (a.cv, c.cv, b.cv) == ("A.pdf", "C.pdf", "B.pdf"), [(t.cv, t.score) for t in top]
        assert a.parts["years"] == 1.0 and a.parts["language"] == 1.0 and a.parts["title"] == 1.0, a.parts
        assert abs(a.parts["skills"] - 3 / 4) < 1e-3 and c.parts["language"] == 0.0, (a.parts, c.parts)
        assert b.parts["degree"] == 0.0 and b.parts["title"] == 0.0 and b.missing, b
        # HR input: weights without the semantic factor, Docker required -> C loses half of its score
        only = {"skills": 60, "years": 40}
        plain = {t.cv: t.score for t in m.rank(jd, None, weights=only)}
        hr = {t.cv: t for t in m.rank(jd, None, weights=only, required=["docker"], important=["Django"])}
        assert hr["C.pdf"].missing_required == ["Docker"] and not hr["A.pdf"].missing_required
        assert hr["C.pdf"].score < plain["C.pdf"] * 0.75 and hr["A.pdf"].score > plain["A.pdf"], (hr, plain)
        jd2 = parse_jd("k", "Kế toán tổng hợp\n# required: MISA\n# weights: skills=1\nSử dụng MISA", m.vocab, m.cfg)
        assert jd2.required == ["MISA"] and jd2.weights == {"skills": 1.0} and "Báo cáo thuế" in jd2.implied, jd2
        # minmax in a pool of two near-equal cosines stretches them to 1 and 0; fixed scaling keeps them close
        sub = {t.cv: t.parts["semantic"] for t in m.rank(jd, None, pool={"A.pdf", "C.pdf"})}
        fix = {t.cv: t.parts["semantic"] for t in m.rank(jd, None, pool={"A.pdf", "C.pdf"},
                                                         scale={"mode": "fixed", "lo": 0.5, "hi": 1.0})}
        assert abs(sub["A.pdf"] - sub["C.pdf"]) == 1.0 and abs(fix["A.pdf"] - fix["C.pdf"]) < 0.05, (sub, fix)
    assert min_years("at least 5 years of experience", m.cfg) == 5.0
    assert normalize_weights({"skills": 3, "years": 1})["skills"] == 0.75
    assert m.vocab.find("viết bài chuẩn SEO, java script") == ["JavaScript", "Viết bài chuẩn SEO"]
    print("match selfcheck OK:", [(t.cv, t.score) for t in top])


if __name__ == "__main__":
    import sys
    main() if len(sys.argv) > 1 else _selfcheck()
