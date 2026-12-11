"""Evaluate CV ranking for JDs: P@k, nDCG@k, MRR, with ablations of the score components.

    python -m match.evaluate --make-template 20           # top-20 per JD -> CSV to label (relevance 0/1/2)
    python -m match.evaluate --labels outputs/match/relevance.csv
    python -m match.evaluate --proxy                      # proxy labels from CV job titles (see below)
    python -m match.evaluate --proxy --no-semantic        # only the variants that need no E5 model

Variants: bm25 (lexical baseline: BM25 of the JD text over the CV profiles), semantic_only (E5),
skills_only, semantic+skills, factors_no_semantic (match.yaml weights without E5), full (match.yaml).
The template pools the top-N of `full`, `bm25` and `semantic_only`, so the labels are not biased towards one ranker.

Relevance CSV: columns jd, cv, relevance (0 = not relevant, 1 = partly, 2 = good fit); missing pairs = 0.
--proxy: a CV is relevant (gain 1) when its job title contains one of the "# proxy_titles:" words of
the JD file. Cheap and noisy (no human judgement): use it to compare variants, report human labels.
The proxy is built from job titles, so it CANNOT judge the title factor (any variant with a title
weight is rewarded by construction): such variants are marked "title_leak" in the report.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .jd import DEFAULT_RECORDS, OUT_DIR, ROOT, Matcher, normalize_weights, parse_jd
from .taxonomy import norm
from .metrics import mrr, ndcg_at_k, precision_at_k

JD_DIR = ROOT / "data" / "external" / "jd_samples"
VARIANTS = {   # name -> weights; "full" = match.yaml, "bm25" is a separate ranker
    "bm25": "bm25",
    "semantic_only": {"semantic": 1.0},
    "skills_only": {"skills": 1.0},
    "semantic+skills": {"semantic": 0.55, "skills": 0.45},
    "factors_no_semantic": "no_semantic",
    "full": None,
}


def variant_weights(name: str, cfg: dict):
    spec = VARIANTS[name]
    if spec == "no_semantic":
        return {k: v for k, v in cfg["weights"].items() if k != "semantic"}
    return cfg["weights"] if spec is None else spec


def ranked_cvs(matcher: Matcher, jd, name: str, bm25) -> list[str]:
    if name == "bm25":
        s = bm25.scores(jd.text)
        return [matcher.cvs[i].cv for i in np.argsort(-s, kind="stable")]
    return [m.cv for m in matcher.rank(jd, None, variant_weights(name, matcher.cfg))]


def proxy_labels(matcher: Matcher, jd_files: list[Path]) -> dict[str, dict[str, float]]:
    out = {}
    for p in jd_files:
        line = next((ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.startswith("# proxy_titles:")), "")
        words = [norm(w) for w in line.split(":", 1)[-1].split(",") if w.strip()]
        out[p.stem] = {c.cv: 1.0 for c in matcher.cvs if words and any(w in norm(c.job_title or "") for w in words)}
    return out


def read_labels(path: Path) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    with open(path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if (row.get("relevance") or "").strip():
                out.setdefault(row["jd"], {})[row["cv"]] = float(row["relevance"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--make-template", type=int, metavar="N")
    mode.add_argument("--labels", type=Path)
    mode.add_argument("--proxy", action="store_true")
    ap.add_argument("--jd-dir", type=Path, default=JD_DIR)
    ap.add_argument("--ks", type=int, nargs="+", default=[5, 10])
    ap.add_argument("--records", type=Path, default=DEFAULT_RECORDS)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--no-semantic", action="store_true", help="skip the variants that need the E5 model")
    args = ap.parse_args()

    from rag.rag import BM25
    matcher = Matcher(args.records, cache_dir=args.out)
    bm25 = BM25([c.profile for c in matcher.cvs])
    names = [n for n in VARIANTS if not (args.no_semantic and n != "bm25"
                                         and variant_weights(n, matcher.cfg).get("semantic", 0) > 0)]
    jd_files = sorted(args.jd_dir.glob("*.txt"))
    jds = {p.stem: parse_jd(p.stem, p.read_text(encoding="utf-8"), matcher.vocab, matcher.cfg) for p in jd_files}
    args.out.mkdir(parents=True, exist_ok=True)

    if args.make_template:
        path = args.out / "relevance_template.csv"
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["jd", "jd_title", "cv", "rank", "score", "job_title", "years", "skills", "relevance"])
            prof = {c.cv: c for c in matcher.cvs}
            for name, jd in jds.items():
                top = matcher.rank(jd, None, variant_weights("factors_no_semantic" if args.no_semantic else "full", matcher.cfg))
                rank = {m.cv: (i, m) for i, m in enumerate(top, 1)}
                pool = [m.cv for m in top[:args.make_template]]
                for other in ["bm25"] + ([] if args.no_semantic else ["semantic_only"]):  # pool: no ranker bias
                    pool += [c for c in ranked_cvs(matcher, jd, other, bm25)[:args.make_template] if c not in pool]
                for cv in sorted(pool, key=lambda c: rank[c][0]):
                    i, m = rank[cv]
                    w.writerow([name, jd.title, m.cv, i, m.score, " ".join((m.job_title or "").split()),
                                round(prof[cv].years, 1), ", ".join(prof[cv].skills[:12]), ""])
        print(f"-> {path} (điền cột relevance 0/1/2 rồi chạy --labels)")
        return

    labels = proxy_labels(matcher, jd_files) if args.proxy else read_labels(args.labels)
    report = {"labels": "proxy_job_title" if args.proxy else str(args.labels), "records": str(args.records), "ks": args.ks,
              "relevant_per_jd": {j: len([v for v in g.values() if v > 0]) for j, g in labels.items()},
              "variants": {}}
    print(f"{'variant':<16}" + "".join(f"  P@{k:<4} nDCG@{k:<3}" for k in args.ks) + "  MRR")
    for vname in names:
        weights = None if vname == "bm25" else normalize_weights(variant_weights(vname, matcher.cfg))
        rows = []
        for name, jd in jds.items():
            gains = labels.get(name, {})
            if not any(v > 0 for v in gains.values()):
                continue
            ranked = ranked_cvs(matcher, jd, vname, bm25)
            rel = {c for c, g in gains.items() if g > 0}
            rows.append({**{f"P@{k}": precision_at_k(ranked, rel, k) for k in args.ks},
                         **{f"nDCG@{k}": ndcg_at_k(ranked, gains, k) for k in args.ks}, "MRR": mrr(ranked, rel)})
        mean = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]} if rows else {}
        leak = bool(args.proxy and weights and weights.get("title", 0) > 0)
        report["variants"][vname] = {"weights": weights or "bm25", "n_jd": len(rows), "title_leak": leak, **mean}
        print(f"{vname:<16}" + "".join(f"  {mean[f'P@{k}']:.3f}  {mean[f'nDCG@{k}']:.3f}  " for k in args.ks)
              + f"  {mean['MRR']:.3f}")
    out = args.out / (("eval_proxy" if args.proxy else "eval") + ("_no_semantic" if args.no_semantic else "") + ".json")
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
