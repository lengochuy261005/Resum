"""Retrieval evaluation for rag/ on questions generated from the parsed records (no manual labels).

    python -m rag.evaluate                       # writes outputs/rag/questions.jsonl and outputs/rag/eval.json

Question types (gold = chunks that contain the answer string, so labels come from the records):
  skill    "Ứng viên nào có kỹ năng {skill}?"   gold CVs = CVs whose SKILLS section mentions the skill
  school   "Ứng viên {name} học trường nào?"    gold chunk = EDUCATION chunk of that CV containing the school
  company  "{name} từng làm ở công ty nào?"     gold chunk = chunk of that CV containing the company
  school_id / company_id: same with "CV_n" instead of the name (tests the metadata filter)
Schools / companies / skills come from the weak labels, so the questions inherit their noise.
Metrics: Recall@k and MRR (CV level for skill questions, chunk level otherwise), per retrieval mode,
with and without the filters guessed from the question.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from match.metrics import mrr, recall_at_k

from .rag import DEFAULT_RECORDS, OUT_DIR, CVIndex, norm

KS = (1, 3, 5, 10)


def make_questions(records: list[dict], index: CVIndex, n_per_type: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    by_cv = defaultdict(list)
    for c in index.chunks:
        by_cv[c.cv].append(c)
    names = Counter(" ".join((r.get("name") or "").split()) for r in records)
    qs = []

    # skill questions: skills present in 2..15 CVs' SKILLS chunks
    skill_cvs = defaultdict(set)
    for r in records:
        for s in r.get("skills", []):
            if len(s) >= 3:
                skill_cvs[s].add(Path(r["cv"]).stem)
    pool = []
    for s in sorted(skill_cvs):
        gold = {c.cv for c in index.chunks if c.section == "SKILLS" and norm(s) in norm(c.text)}
        if 2 <= len(gold) <= 15:
            pool.append({"type": "skill", "question": f"Ứng viên nào có kỹ năng {s}?", "answer": s,
                         "gold_cvs": sorted(gold)})
    qs += rng.sample(pool, min(n_per_type, len(pool)))

    for typ, ent, template, template_id in (
            ("school", "SCHOOL", "Ứng viên {name} học trường nào?", "{cv} học trường nào?"),
            ("company", "ORG", "{name} từng làm ở công ty nào?", "{cv} từng làm ở công ty nào?")):
        pool = []
        for r in records:
            cv, name = Path(r["cv"]).stem, " ".join((r.get("name") or "").split())
            vals = [v for s in r.get("sections", []) for v in s.get("entities", {}).get(ent, [])]
            if not vals:
                continue
            gold = sorted({c.id for c in by_cv[cv] if norm(vals[0]) in norm(c.text)})
            if gold:
                pool.append((cv, name, vals[0], gold))
        for cv, name, val, gold in rng.sample(pool, min(n_per_type, len(pool))):
            if name and names[name] == 1:   # names reused across CV templates would be ambiguous
                qs.append({"type": typ, "question": template.format(name=name), "answer": val,
                           "cv": cv, "gold_chunks": gold})
            qs.append({"type": f"{typ}_id", "question": template_id.format(cv=cv), "answer": val,
                       "cv": cv, "gold_chunks": gold})
    return qs


def evaluate(index: CVIndex, qs: list[dict]) -> dict:
    res: dict = {}
    for mode in ("bm25", "dense", "hybrid"):
        for use_f in (False, True):
            per_type = defaultdict(list)
            for q in qs:
                filters = index.guess_filters(q["question"]) if use_f else {}
                hits = index.search(q["question"], max(KS) * 3, mode, **filters)
                if q["type"] == "skill":
                    ranked = list(dict.fromkeys(c.cv for c, _ in hits))   # CV level, dedup in rank order
                    gold = set(q["gold_cvs"])
                else:
                    ranked, gold = [str(c.id) for c, _ in hits], {str(i) for i in q["gold_chunks"]}
                per_type[q["type"]].append({**{f"R@{k}": recall_at_k(ranked, gold, k) for k in KS},
                                            "MRR": mrr(ranked[:max(KS)], gold)})
            key = f"{mode}{'+filters' if use_f else ''}"
            res[key] = {t: {"n": len(v), **{m: round(float(np.mean([x[m] for x in v])), 4) for m in v[0]}}
                        for t, v in per_type.items()}
            allv = [x for v in per_type.values() for x in v]
            res[key]["all"] = {"n": len(allv), **{m: round(float(np.mean([x[m] for x in allv])), 4) for m in allv[0]}}
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", type=Path, default=DEFAULT_RECORDS)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--n", type=int, default=100, help="questions per type")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    records = [json.loads(ln) for ln in args.records.read_text(encoding="utf-8").splitlines() if ln]
    index = CVIndex.load(args.out)
    qs = make_questions(records, index, args.n, args.seed)
    with open(args.out / "questions.jsonl", "w", encoding="utf-8") as f:
        for q in qs:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    res = evaluate(index, qs)
    report = {"n_questions": len(qs), "by_type": dict(Counter(q["type"] for q in qs)), "seed": args.seed,
              "chunks": len(index.chunks), "results": res}
    (args.out / "eval.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    types = list(report["by_type"]) + ["all"]
    print(f"{len(qs)} questions {report['by_type']}, {len(index.chunks)} chunks")
    print(f"{'mode':<16}" + "".join(f"{t:>18}" for t in types))
    for key, r in res.items():
        print(f"{key:<16}" + "".join(f"{'R@5 %.2f MRR %.2f' % (r[t]['R@5'], r[t]['MRR']):>18}" for t in types))
    print(f"-> {args.out / 'eval.json'}")


if __name__ == "__main__":
    main()
