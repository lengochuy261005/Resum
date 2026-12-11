"""Question answering over the CV collection: section chunks -> dense (E5) + BM25 retrieval -> answer.

    python -m rag.rag --build                                  # chunk + embed all CVs -> outputs/rag/
    python -m rag.rag "Ứng viên nào biết Photoshop và Illustrator?"
    python -m rag.rag "CV_12 học trường nào?" --k 3            # "CV_n" in the question filters to that CV
    python -m rag.rag                                          # selfcheck (no model download)

Chunks are CV sections (long ones split on line boundaries), each prefixed with candidate name, CV id and
section title so that "Ứng viên X học ở đâu" can reach the EDUCATION chunk. Retrieval = reciprocal rank
fusion of dense and BM25 rankings, with optional cv / section filters (also guessed from the question).
Answer: if Ollama runs locally (http://localhost:11434) a local model writes it from the retrieved chunks;
otherwise the answer is extractive (the chunks themselves + sources). CV data never leaves the machine.

Skill knowledge base (data/external/skills/taxonomy.yaml, see match/taxonomy.py):
  - "Vị trí kế toán tổng hợp cần kỹ năng gì?" is answered from the taxonomy (mode "skill_kb"), not from CVs;
  - "Tìm ứng viên phù hợp vị trí kế toán" is expanded with the core skills of that position before retrieval,
    so CVs that list MISA / báo cáo thuế are found even though the question does not name those skills.
    python -m rag.rag "Vị trí Data Analyst cần kỹ năng gì?"
"""
from __future__ import annotations

import argparse
import json
import math
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RECORDS = ROOT / "outputs" / "records" / "records_weak.jsonl"
OUT_DIR = ROOT / "outputs" / "rag"
OLLAMA_URL = "http://localhost:11434"
MAX_CHARS = 900
RRF_K = 60

SECTION_VI = {"NAME": "Họ tên", "JOB_TITLE": "Vị trí", "CONTACT": "Liên hệ", "SUMMARY": "Giới thiệu",
              "EDUCATION": "Học vấn", "EXPERIENCE": "Kinh nghiệm làm việc", "SKILLS": "Kỹ năng",
              "CERTIFICATION": "Chứng chỉ", "PROJECT": "Dự án", "ACHIEVEMENT": "Thành tích",
              "LANGUAGE": "Ngoại ngữ", "REFERENCE": "Tham chiếu", "OTHER": "Khác"}
# question words -> section filter (lowercase NFC substrings)
SECTION_HINTS = {
    "EDUCATION": ["học trường", "trường nào", "tốt nghiệp", "học vấn", "bằng cấp", "chuyên ngành", "gpa", "education"],
    "EXPERIENCE": ["làm ở", "công ty", "kinh nghiệm làm việc", "từng làm", "đã làm", "experience"],
    "CERTIFICATION": ["chứng chỉ", "certificate", "ielts", "toeic"],
    "CONTACT": ["email", "số điện thoại", "liên hệ", "địa chỉ", "sđt"],
}
# skill knowledge base: question about what a position needs / question looking for people for a position
KB_HINTS = ["cần kỹ năng", "kỹ năng gì", "kỹ năng nào", "yêu cầu gì", "cần những gì", "cần biết gì", "what skills"]
FIT_HINTS = ["phù hợp", "cho vị trí", "ứng tuyển vị trí", "làm vị trí", "tìm ứng viên", "suitable for"]
_TOKEN = re.compile(r"\w+")


def terms(text: str) -> list[str]:
    """Syllables plus syllable bigrams, so "kế toán" also matches as one term ("kế_toán")."""
    toks = _TOKEN.findall(norm(text))
    return toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
_TAX = None


def taxonomy():
    global _TAX
    if _TAX is None:
        from match.taxonomy import Taxonomy
        _TAX = Taxonomy()
    return _TAX


def skill_kb(question: str) -> dict | None:
    """Answer "what does position X need" from the taxonomy; None when the question is not of that kind."""
    q = norm(question)
    if not any(h in q for h in KB_HINTS) or re.search(r"\bcv[_ ]?\d+\b", q):
        return None
    tax = taxonomy()
    pos = tax.position_named(question)
    if pos is None:
        return None
    by_group: dict[str, list[str]] = {}
    for s in pos.skills:
        by_group.setdefault(tax.skills[s].group, []).append(s)
    text = "\n".join(f"- {g}: {', '.join(ss)}" for g, ss in by_group.items())
    return {"question": question, "mode": "skill_kb", "filters": {"position": pos.name},
            "answer": f"Vị trí {pos.name} (ngành {tax.industries[pos.industry]}) thường cần:\n{text}",
            "sources": [{"cv": "KB", "section": "SKILL_KB", "name": pos.name, "text": text, "score": 1.0}]}


def expand_question(question: str) -> tuple[str, str | None]:
    """(question + core skills of the position it asks candidates for, position name) or (question, None)."""
    q = norm(question)
    if not any(h in q for h in FIT_HINTS):
        return question, None
    pos = taxonomy().position_named(question)
    return (f"{question} {', '.join(pos.skills)}", pos.name) if pos else (question, None)


def norm(s: str) -> str:
    return " ".join(unicodedata.normalize("NFC", s).lower().split())


@dataclass
class Chunk:
    id: int
    cv: str
    section: str
    name: str
    text: str            # raw section text (shown to the user)

    @property
    def passage(self) -> str:
        return f"Ứng viên {self.name} ({self.cv}) - {SECTION_VI.get(self.section, self.section)}:\n{self.text}"


def make_chunks(records: list[dict], max_chars: int = MAX_CHARS) -> list[Chunk]:
    chunks: list[Chunk] = []
    for r in records:
        cv, name = Path(r["cv"]).stem, " ".join((r.get("name") or "").split()) or Path(r["cv"]).stem
        for sec in r.get("sections", []):
            if sec["label"] == "NAME" or not sec["text"].strip():
                continue
            buf = ""
            for line in sec["text"].splitlines():
                if buf and len(buf) + len(line) + 1 > max_chars:
                    chunks.append(Chunk(len(chunks), cv, sec["label"], name, buf))
                    buf = ""
                buf = f"{buf}\n{line}" if buf else line
            if buf.strip():
                chunks.append(Chunk(len(chunks), cv, sec["label"], name, buf))
    return chunks


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.tfs = [Counter(terms(d)) for d in docs]
        self.lens = np.array([sum(tf.values()) for tf in self.tfs], np.float32)
        self.avg = float(self.lens.mean()) if len(docs) else 0.0
        df = Counter(t for tf in self.tfs for t in tf)
        self.idf = {t: math.log(1 + (len(docs) - n + 0.5) / (n + 0.5)) for t, n in df.items()}
        self.k1, self.b = k1, b

    def scores(self, query: str) -> np.ndarray:
        q = set(terms(query))
        out = np.zeros(len(self.tfs), np.float32)
        for i, tf in enumerate(self.tfs):
            denom_base = self.k1 * (1 - self.b + self.b * self.lens[i] / max(self.avg, 1e-9))
            out[i] = sum(self.idf[t] * tf[t] * (self.k1 + 1) / (tf[t] + denom_base) for t in q if t in tf)
        return out


class CVIndex:
    def __init__(self, chunks: list[Chunk], vecs: np.ndarray | None, embedder=None) -> None:
        self.chunks, self.vecs, self._emb = chunks, vecs, embedder
        self.bm25 = BM25([c.passage for c in chunks])
        self._qcache: dict[str, np.ndarray] = {}

    # ---------------------------------------------------------------- build / load
    @classmethod
    def build(cls, records_path: Path = DEFAULT_RECORDS, out_dir: Path = OUT_DIR, embedder=None) -> CVIndex:
        from match.embed import cached_encode
        records = [json.loads(ln) for ln in Path(records_path).read_text(encoding="utf-8").splitlines() if ln]
        chunks = make_chunks(records)
        idx = cls(chunks, None, embedder)
        idx.vecs = cached_encode(idx.emb, [f"{c.cv}#{c.id}" for c in chunks], [c.passage for c in chunks],
                                 out_dir / "chunk_embeddings.npz")
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "chunks.jsonl", "w", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
        np.save(out_dir / "vectors.npy", idx.vecs)
        return idx

    @classmethod
    def load(cls, out_dir: Path = OUT_DIR, embedder=None) -> CVIndex:
        chunks = [Chunk(**json.loads(ln)) for ln in (out_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines()]
        return cls(chunks, np.load(out_dir / "vectors.npy"), embedder)

    @property
    def emb(self):
        if self._emb is None:
            from match.embed import Embedder
            self._emb = Embedder()
        return self._emb

    # ---------------------------------------------------------------- retrieval
    @staticmethod
    def guess_filters(question: str) -> dict:
        q = norm(question)
        f = {}
        if m := re.search(r"\bcv[_ ]?(\d+)\b", q):
            f["cv"] = f"CV_{m.group(1)}"
        for sec, hints in SECTION_HINTS.items():
            if any(h in q for h in hints):
                f["section"] = sec
                break
        return f

    def search(self, question: str, k: int = 5, mode: str = "hybrid", cv: str | None = None,
               section: str | None = None) -> list[tuple[Chunk, float]]:
        keep = np.array([(cv is None or c.cv == cv) and (section is None or c.section == section)
                         for c in self.chunks])
        if not keep.any():
            return []
        ranks = []
        if mode in ("dense", "hybrid"):
            if question not in self._qcache:     # evaluation asks the same question in several modes
                self._qcache[question] = self.emb.encode([question], "query")[0]
            ranks.append(self.vecs @ self._qcache[question])
        if mode in ("bm25", "hybrid"):
            ranks.append(self.bm25.scores(question))
        fused = np.zeros(len(self.chunks))
        for s in ranks:
            s = np.where(keep, s, -np.inf)
            order = np.argsort(-s, kind="stable")
            fused[order] += 1.0 / (RRF_K + np.arange(1, len(order) + 1))   # reciprocal rank fusion
        fused[~keep] = -np.inf
        top = np.argsort(-fused, kind="stable")[:k]
        return [(self.chunks[i], float(fused[i])) for i in top if np.isfinite(fused[i])]


# ---------------------------------------------------------------- answering
def ollama_model(url: str = OLLAMA_URL) -> str | None:
    """First installed model if a local Ollama server answers, else None."""
    import urllib.request
    try:
        with urllib.request.urlopen(f"{url}/api/tags", timeout=1.5) as r:
            models = json.loads(r.read().decode("utf-8")).get("models", [])
        return models[0]["name"] if models else None
    except (OSError, ValueError):
        return None


def answer(index: CVIndex, question: str, k: int = 5, use_filters: bool = True, model: str | None = None,
           url: str = OLLAMA_URL, use_kb: bool = True) -> dict:
    if use_kb and (kb := skill_kb(question)):
        return kb
    filters = index.guess_filters(question) if use_filters else {}
    query, position = expand_question(question) if use_kb else (question, None)
    hits = index.search(query, k, **filters)
    if not hits and filters.get("section"):          # wrong section guess: retry with the cv filter only
        filters.pop("section")
        hits = index.search(query, k, **filters)
    if position:
        filters = {**filters, "position": position}
    sources = [{"cv": c.cv, "section": c.section, "name": c.name, "text": c.text, "score": round(s, 4)}
               for c, s in hits]
    model = model or ollama_model(url)
    if model and hits:
        import urllib.request
        ctx = "\n\n".join(f"[{i}] {c.passage}" for i, (c, _) in enumerate(hits, 1))
        prompt = ("Bạn là trợ lý tuyển dụng. Chỉ dựa vào các đoạn CV dưới đây, trả lời ngắn gọn bằng tiếng Việt "
                  "và ghi nguồn dạng [số]. Nếu không có thông tin, nói rõ là không tìm thấy.\n\n"
                  f"{ctx}\n\nCâu hỏi: {question}\nTrả lời:")
        req = urllib.request.Request(f"{url}/api/generate", method="POST",
                                     data=json.dumps({"model": model, "prompt": prompt, "stream": False,
                                                      "options": {"temperature": 0, "seed": 42}}).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                text = json.loads(r.read().decode("utf-8"))["response"].strip()
            return {"question": question, "mode": f"ollama:{model}", "filters": filters, "answer": text,
                    "sources": sources}
        except (OSError, ValueError, KeyError):
            pass                                       # fall back to the extractive answer
    lines = [f"[{i}] {s['name']} ({s['cv']}, {SECTION_VI.get(s['section'], s['section'])}): "
             + " | ".join(ln.strip() for ln in s["text"].splitlines() if ln.strip())[:300]
             for i, s in enumerate(sources, 1)]
    text = "\n".join(lines) if lines else "Không tìm thấy đoạn CV phù hợp."
    return {"question": question, "mode": "extractive", "filters": filters, "answer": text, "sources": sources}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="?")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--records", type=Path, default=DEFAULT_RECORDS)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--no-filters", action="store_true")
    ap.add_argument("--ollama-model")
    args = ap.parse_args()
    if args.build:
        idx = CVIndex.build(args.records, args.out)
        print(f"{len(idx.chunks)} chunks from {len({c.cv for c in idx.chunks})} CVs -> {args.out}")
    if args.question:
        idx = CVIndex.load(args.out)
        res = answer(idx, args.question, args.k, not args.no_filters, args.ollama_model)
        print(f"[{res['mode']}] filters={res['filters']}\n{res['answer']}")


def _selfcheck() -> None:
    class FakeEmb:
        name = "fake"

        def encode(self, texts, kind="passage"):
            words = ["photoshop", "python", "đại học", "công ty"]
            v = np.array([[norm(t).count(w) for w in words] for t in texts], np.float32) + 1e-3
            return v / np.linalg.norm(v, axis=1, keepdims=True)

    recs = [{"cv": "CV_1.pdf", "name": "An", "sections": [
                {"label": "SKILLS", "text": "Photoshop\nIllustrator"},
                {"label": "EDUCATION", "text": "Đại học Mỹ thuật"}]},
            {"cv": "CV_2.pdf", "name": "Bình", "sections": [
                {"label": "SKILLS", "text": "Python\nSQL"},
                {"label": "EXPERIENCE", "text": "Công ty ABC\n" + "Lập trình viên\n" * 120}]}]
    chunks = make_chunks(recs)
    assert sum(c.section == "EXPERIENCE" for c in chunks) >= 2, "long section must be split"
    emb = FakeEmb()
    idx = CVIndex(chunks, emb.encode([c.passage for c in chunks]), emb)
    assert idx.search("ai biết Photoshop", 1)[0][0].cv == "CV_1"
    assert idx.guess_filters("CV_2 từng làm ở công ty nào?") == {"cv": "CV_2", "section": "EXPERIENCE"}
    res = answer(idx, "CV_1 học trường nào?", 2, model=None, url="http://127.0.0.1:9")
    assert res["mode"] == "extractive" and res["sources"][0]["section"] == "EDUCATION", res
    kb = answer(idx, "Vị trí kế toán tổng hợp cần kỹ năng gì?", 2, model=None, url="http://127.0.0.1:9")
    assert kb["mode"] == "skill_kb" and "MISA" in kb["answer"], kb
    assert skill_kb("CV_2 có kỹ năng gì?") is None and skill_kb("Ai biết Photoshop?") is None
    q, pos = expand_question("Tìm ứng viên phù hợp vị trí thiết kế đồ họa")
    assert pos == "Thiết kế đồ họa" and "Photoshop" in q and expand_question("Ai biết Photoshop?")[1] is None
    fit = answer(idx, "Tìm ứng viên phù hợp vị trí thiết kế đồ họa", 1, model=None, url="http://127.0.0.1:9")
    assert fit["filters"] == {"position": "Thiết kế đồ họa"} and fit["sources"][0]["cv"] == "CV_1", fit
    print("rag selfcheck OK")


if __name__ == "__main__":
    import sys
    main() if len(sys.argv) > 1 else _selfcheck()
