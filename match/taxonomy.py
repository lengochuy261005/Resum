"""Multi-industry skill taxonomy (data/external/skills/taxonomy.yaml): industry -> group -> skill, position -> skills.

    python -m match.taxonomy export                      # outputs/skills/skills.json + position_skills.json
    python -m match.taxonomy mine --jd-dir data/jd_corpus          # count skills in a JD corpus
    python -m match.taxonomy mine --jd-dir data/jd_corpus --llm    # + new-skill candidates from local Ollama
    python -m match.taxonomy                             # selfcheck

JD corpus = *.txt (first non-comment line is the title) and / or *.jsonl with {"title", "text"} per line
(optional "industry", "source", "url", "date" are copied to the report). `mine` writes, per run date:
  skills.json           every skill: aliases, industry, group, n_jd, share of JDs
  position_skills.json  every position seen: n_jd and its skills with the share of that position's JDs
  candidates.json       (--llm) phrases the LLM calls skills that the taxonomy does not know, with counts;
                        a human moves the good ones into taxonomy.yaml
The LLM runs locally through Ollama (same server as rag/); nothing is sent to an external API.
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TAXONOMY = ROOT / "data" / "external" / "skills" / "taxonomy.yaml"
OUT_DIR = ROOT / "outputs" / "skills"


def norm(s: str) -> str:
    return " ".join(unicodedata.normalize("NFC", str(s)).lower().split())


def usable(form: str) -> bool:
    """1-2 letter alphabetic forms ("r", "go", "ai") are also ordinary words: never match them alone."""
    return len(form) >= 3 or not form.isalpha()


def boundary_re(forms) -> re.Pattern:
    return re.compile(r"(?<![\w#+])(?:" + "|".join(map(re.escape, sorted(forms, key=len, reverse=True)))
                      + r")(?![\w#+])")


@dataclass(frozen=True)
class Skill:
    name: str
    industry: str        # industry key, or "common"
    group: str
    soft: bool


@dataclass(frozen=True)
class Position:
    name: str
    industry: str
    titles: tuple[str, ...]    # lowercase keywords looked up in a job title
    skills: tuple[str, ...]    # canonical core skills


class Taxonomy:
    def __init__(self, path: Path = DEFAULT_TAXONOMY) -> None:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        self.version = raw.get("version", "")
        soft_groups = set(raw.get("soft_groups", []))
        self.industries = {"common": raw["common"]["name"], **{k: v["name"] for k, v in raw["industries"].items()}}
        self.skills: dict[str, Skill] = {}
        self.forms: dict[str, set[str]] = {}
        self.positions: list[Position] = []
        owner: dict[str, str] = {}
        for key, block in [("common", raw["common"]), *raw["industries"].items()]:
            for group, skills in block["groups"].items():
                for name, aliases in skills.items():
                    name = str(name)
                    if name in self.skills:
                        raise ValueError(f"skill listed twice: {name}")
                    self.skills[name] = Skill(name, key, group, group in soft_groups)
                    forms = {f for f in map(norm, [name, *(aliases or [])]) if usable(f)}
                    for f in forms:
                        if owner.setdefault(f, name) != name:
                            raise ValueError(f"form {f!r} belongs to both {owner[f]!r} and {name!r}")
                    self.forms[name] = forms
            for pname, p in block.get("positions", {}).items():
                self.positions.append(Position(pname, key, tuple(map(norm, p["titles"])), tuple(p["skills"])))
        for p in self.positions:      # checked last: a position may use a skill of an industry defined below it
            if unknown := [s for s in p.skills if s not in self.skills]:
                raise ValueError(f"position {p.name!r} uses unknown skills {unknown}")
        self._title_re = [(p, kw, boundary_re([kw])) for p in self.positions for kw in p.titles]

    def position_for(self, title: str | None) -> Position | None:
        """Position named in `title`: its own name first, else the longest title keyword (file order breaks ties)."""
        t = norm(title or "")
        hits = [(norm(p.name) in t, len(kw), -i, p) for i, (p, kw, rx) in enumerate(self._title_re) if rx.search(t)]
        return max(hits, key=lambda h: h[:3])[3] if hits else None

    def position_named(self, text: str) -> Position | None:
        """Position whose own name occurs in free text (e.g. a RAG question), else the keyword lookup."""
        t = norm(text)
        named = [p for p in self.positions if norm(p.name) in t]
        return max(named, key=lambda p: len(p.name)) if named else self.position_for(text)

    def to_json(self) -> dict:
        return {
            "version": self.version, "industries": self.industries,
            "skills": [{"name": s.name, "aliases": sorted(self.forms[s.name]), "industry": s.industry,
                        "group": s.group, "soft": s.soft} for s in self.skills.values()],
            "positions": [{"name": p.name, "industry": p.industry, "titles": list(p.titles),
                           "skills": list(p.skills)} for p in self.positions],
        }


# ---------------------------------------------------------------- JD corpus mining
def read_corpus(jd_dir: Path) -> list[dict]:
    jds = []
    for p in sorted(jd_dir.glob("*.txt")):
        lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
        if lines:
            jds.append({"id": p.stem, "title": lines[0], "text": "\n".join(lines)})
    for p in sorted(jd_dir.glob("*.jsonl")):
        for i, ln in enumerate(p.read_text(encoding="utf-8").splitlines()):
            if ln.strip():
                d = json.loads(ln)
                jds.append({"id": d.get("id") or f"{p.stem}#{i}", **d, "text": f"{d.get('title', '')}\n{d.get('text', '')}"})
    return jds


LLM_PROMPT = ("Liệt kê các KỸ NĂNG, CÔNG CỤ, PHẦN MỀM, CHỨNG CHỈ mà tin tuyển dụng sau yêu cầu. "
              "Chỉ trả về một mảng JSON các chuỗi ngắn (tối đa 5 từ mỗi chuỗi), không giải thích.\n\n{jd}\n\nJSON:")


def llm_skills(text: str, model: str, url: str) -> list[str]:
    """Skill phrases proposed by a local Ollama model for one JD ([] when the answer is not a JSON list)."""
    import urllib.request
    req = urllib.request.Request(f"{url}/api/generate", method="POST", headers={"Content-Type": "application/json"},
                                 data=json.dumps({"model": model, "prompt": LLM_PROMPT.format(jd=text[:4000]),
                                                  "stream": False, "options": {"temperature": 0, "seed": 42}}).encode())
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            out = json.loads(r.read().decode("utf-8"))["response"]
        m = re.search(r"\[.*\]", out, re.S)
        return [norm(s) for s in json.loads(m.group(0)) if isinstance(s, str) and 2 <= len(s) <= 60] if m else []
    except (OSError, ValueError, KeyError):
        return []


def mine(jds: list[dict], vocab, tax: Taxonomy, llm=None) -> dict:
    """Count taxonomy skills per JD and per position; `llm(text) -> [phrase]` adds unknown-skill candidates."""
    n_skill, by_pos, n_pos, cand = Counter(), defaultdict(Counter), Counter(), Counter()
    known = {f for fs in vocab.forms.values() for f in fs}
    for jd in jds:
        found = vocab.find(jd["text"])
        n_skill.update(found)
        if pos := tax.position_for(jd.get("title")):
            n_pos[pos.name] += 1
            by_pos[pos.name].update(found)
        if llm:
            cand.update({p for p in llm(jd["text"]) if p not in known and not vocab.find(p)})
    n = max(len(jds), 1)
    skills = [{**s, "n_jd": n_skill[s["name"]], "share": round(n_skill[s["name"]] / n, 4)}
              for s in tax.to_json()["skills"]]
    positions = [{"name": p.name, "industry": p.industry, "n_jd": n_pos[p.name], "seed_skills": list(p.skills),
                  "skills": [{"skill": s, "n_jd": c, "share": round(c / n_pos[p.name], 4)}
                             for s, c in by_pos[p.name].most_common()]}
                 for p in tax.positions]
    return {"n_jd": len(jds), "taxonomy_version": tax.version,
            "skills": sorted(skills, key=lambda s: (-s["n_jd"], s["name"])), "positions": positions,
            "candidates": [{"phrase": p, "n_jd": c} for p, c in cand.most_common()]}


def write_report(rep: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    head = {"n_jd": rep["n_jd"], "taxonomy_version": rep["taxonomy_version"]}
    for name in ("skills", "positions", "candidates"):
        fname = "position_skills.json" if name == "positions" else f"{name}.json"
        (out / fname).write_text(json.dumps({**head, name: rep[name]}, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export")
    ex.add_argument("--out", type=Path, default=OUT_DIR)
    mi = sub.add_parser("mine")
    mi.add_argument("--jd-dir", type=Path, required=True)
    mi.add_argument("--out", type=Path, default=None)
    mi.add_argument("--llm", action="store_true", help="ask the local Ollama model for unknown skills")
    mi.add_argument("--ollama-model")
    args = ap.parse_args()

    tax = Taxonomy()
    if args.cmd == "export":
        rep = mine([], _TaxVocab(tax), tax)
        write_report(rep, args.out)
        print(f"{len(tax.skills)} skills, {len(tax.positions)} positions, {len(tax.industries) - 1} industries -> {args.out}")
        return
    from .jd import DEFAULT_CFG, DEFAULT_RECORDS, SkillVocab
    cfg = yaml.safe_load(DEFAULT_CFG.read_text(encoding="utf-8"))
    records = [json.loads(ln) for ln in DEFAULT_RECORDS.read_text(encoding="utf-8").splitlines() if ln] \
        if DEFAULT_RECORDS.exists() else []
    vocab = SkillVocab(records, cfg, tax)
    llm = None
    if args.llm:
        from rag.rag import OLLAMA_URL, ollama_model
        model = args.ollama_model or ollama_model()
        if not model:
            raise SystemExit("Không thấy Ollama ở http://localhost:11434 (bỏ --llm để chỉ đếm theo từ điển).")
        llm = lambda text: llm_skills(text, model, OLLAMA_URL)      # noqa: E731
    jds = read_corpus(args.jd_dir)
    rep = mine(jds, vocab, tax, llm)
    out = args.out or OUT_DIR / f"mine_{date.today().isoformat()}"
    write_report(rep, out)
    seen = [p for p in rep["positions"] if p["n_jd"]]
    print(f"{rep['n_jd']} JD, {sum(s['n_jd'] > 0 for s in rep['skills'])} skills seen, {len(seen)} positions, "
          f"{len(rep['candidates'])} candidates -> {out}")


class _TaxVocab:
    """Taxonomy-only vocabulary (no CV records): enough for `export` and the selfcheck."""

    def __init__(self, tax: Taxonomy) -> None:
        self.forms = tax.forms
        self._re = {c: boundary_re(f) for c, f in tax.forms.items()}

    def find(self, text: str) -> list[str]:
        from .jd import find_spans
        return find_spans(self._re, norm(text))


def _selfcheck() -> None:
    tax = Taxonomy()
    assert len(tax.industries) >= 20 and len(tax.skills) > 300, (len(tax.industries), len(tax.skills))
    assert tax.position_for("Kế toán tổng hợp").name == "Kế toán tổng hợp"
    assert tax.position_for("Senior Backend Developer (Python)").industry == "it"
    assert tax.position_for("Giám sát thi công công trình").industry == "construction"
    assert tax.position_for("Xin chào") is None
    assert tax.skills["Giao tiếp"].soft and not tax.skills["Python"].soft
    assert "go" not in tax.forms["Go"] and "golang" in tax.forms["Go"]
    vocab = _TaxVocab(tax)
    jds = [{"id": "a", "title": "Kế toán tổng hợp", "text": "Kế toán tổng hợp\nLập báo cáo tài chính, báo cáo thuế, dùng MISA và Excel"},
           {"id": "b", "title": "Kế toán thuế", "text": "Kế toán thuế\nKê khai thuế trên HTKK, Excel"}]
    rep = mine(jds, vocab, tax, llm=lambda t: ["excel", "phần mềm xyz"])
    acc = next(p for p in rep["positions"] if p["name"] == "Kế toán tổng hợp")
    assert acc["n_jd"] == 1 and {"skill": "MISA", "n_jd": 1, "share": 1.0} in acc["skills"], acc
    assert next(s for s in rep["skills"] if s["name"] == "Microsoft Excel")["share"] == 1.0
    assert rep["candidates"] == [{"phrase": "phần mềm xyz", "n_jd": 2}], rep["candidates"]
    print(f"taxonomy selfcheck OK: {len(tax.industries) - 1} industries, {len(tax.skills)} skills, {len(tax.positions)} positions")


if __name__ == "__main__":
    import sys
    main() if len(sys.argv) > 1 else _selfcheck()
