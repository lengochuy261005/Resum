"""End-to-end field evaluation: the final record (name, contacts, schools, companies, skills) vs hand-checked gold.

    python -m scripts.e2e_eval --make-template            # -> outputs/e2e_gold/<date>/gold_template.json
    python -m scripts.e2e_eval --gold outputs/e2e_gold/<date>/gold.json

Template: ~50 CVs from the v5 test split (20 real text-layer PDFs, 25 image CVs, the DOCX test files), each
pre-filled with the current pipeline output. Correct every field by hand, set "checked": true, save as gold.json.
Only checked CVs are scored. Pre-filling saves time but can anchor the annotator: read the CV, not the guess.

Scores per input branch: single fields (name, job_title) = exact match after normalization (NFC, lowercase,
spaces collapsed); list fields = micro precision / recall / F1 over normalized values.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from collections import defaultdict
from datetime import date
from pathlib import Path

from config import NER_WEIGHTS
from cvparse.structure import CVExtractor
from ner.predict import NerPredictor

ROOT = Path(__file__).resolve().parents[1]
SINGLE = ("name", "job_title")
LISTS = ("email", "phone", "schools", "companies", "skills")


def norm(v: str) -> str:
    v = " ".join(unicodedata.normalize("NFC", v).lower().split())
    return re.sub(r"[\s.()-]", "", v) if re.fullmatch(r"[+\d\s.()-]{8,}", v) else v  # phones: digits only


def fields(rec: dict) -> dict:
    ents = lambda typ, secs: [v for s in rec["sections"] if s["label"] in secs for v in s["entities"].get(typ, [])]  # noqa: E731
    uniq = lambda xs: list(dict.fromkeys(" ".join(x.split()) for x in xs))  # noqa: E731
    return {"name": " ".join((rec.get("name") or "").split()), "job_title": " ".join((rec.get("job_title") or "").split()),
            "email": rec["contacts"].get("email", []), "phone": rec["contacts"].get("phone", []),
            "schools": uniq(ents("SCHOOL", {"EDUCATION"})), "companies": uniq(ents("ORG", {"EXPERIENCE"})),
            "skills": uniq(rec.get("skills", []))}


def pick() -> list[tuple[str, Path]]:
    split = json.loads((ROOT / "data/processed/yolo/v5/split.json").read_text(encoding="utf-8"))["cv"]
    test = sorted(int(c.split("_")[1]) for c in split["test"])
    rest = sorted(int(c.split("_")[1]) for s in ("train", "val") for c in split[s])
    img_of = {r["cv"]: r["file_goc"] for r in csv.DictReader(open(ROOT / "data/raw/cv_moi/ma_cv.csv", encoding="utf-8"))}
    real_pdf = [n for n in test + rest if 253 <= n <= 335 and (ROOT / f"data/raw/cv/CV_{n}.pdf").exists()][:20]
    images = [n for n in test if f"CV_{n}" in img_of][:25]
    return ([(f"CV_{n}", ROOT / f"data/raw/cv/CV_{n}.pdf") for n in real_pdf]
            + [(f"CV_{n}", ROOT / "data/raw/cv_moi" / img_of[f"CV_{n}"]) for n in images]
            + [(p.stem, p) for p in sorted((ROOT / "outputs/tests/docx_test").glob("*.docx"))])


def score(items: list[dict], preds: dict[str, dict]) -> dict:
    acc = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))  # branch -> field -> [tp, n_pred, n_gold]
    for it in items:
        g, p = it["gold"], preds[it["cv"]]
        for b in (it["branch"], "all"):
            for f in SINGLE:
                acc[b][f][0] += norm(g[f]) == norm(p[f])
                acc[b][f][1] += 1
                acc[b][f][2] += 1
            for f in LISTS:
                gs, ps = {norm(x) for x in g[f]}, {norm(x) for x in p[f]}
                acc[b][f][0] += len(gs & ps)
                acc[b][f][1] += len(ps)
                acc[b][f][2] += len(gs)
    out = {}
    for b, fs in acc.items():
        out[b] = {}
        for f, (tp, npred, ngold) in fs.items():
            pr, rc = tp / npred if npred else 0.0, tp / ngold if ngold else 0.0
            out[b][f] = {"accuracy": round(pr, 4)} if f in SINGLE else \
                {"P": round(pr, 4), "R": round(rc, 4), "F1": round(2 * pr * rc / (pr + rc), 4) if pr + rc else 0.0, "n_gold": ngold}
    return out


def _selfcheck() -> None:
    g = {"name": "Trần Thị B", "job_title": "Kế toán", "email": ["a@b.vn"], "phone": ["0903 123 456"],
         "schools": ["ĐH Kinh tế"], "companies": ["ABC", "XYZ"], "skills": ["Excel"]}
    p = {**g, "name": "trần  thị b", "phone": ["0903123456"], "companies": ["ABC"], "skills": ["Excel", "Word"]}
    s = score([{"cv": "x", "branch": "pdf", "gold": g}], {"x": p})["all"]
    assert s["name"]["accuracy"] == 1 and s["phone"]["F1"] == 1, s
    assert s["companies"]["R"] == 0.5 and s["skills"]["P"] == 0.5, s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--make-template", action="store_true")
    mode.add_argument("--gold", type=Path)
    args = ap.parse_args()
    _selfcheck()
    ext = CVExtractor(NerPredictor(NER_WEIGHTS))

    if args.make_template:
        out = ROOT / "outputs/e2e_gold" / str(date.today())
        out.mkdir(parents=True, exist_ok=True)
        items = []
        for cv, path in pick():
            rec = ext.extract(path)
            items.append({"cv": cv, "file": str(path.relative_to(ROOT)), "branch": rec["layout_source"],
                          "checked": False, "gold": fields(rec)})
            print(f"{cv} ({rec['layout_source']})", flush=True)
        (out / "gold_template.json").write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{len(items)} CVs -> {out / 'gold_template.json'}")
        return

    items = [it for it in json.loads(args.gold.read_text(encoding="utf-8")) if it.get("checked")]
    preds = {it["cv"]: fields(ext.extract(ROOT / it["file"])) for it in items}
    res = {"gold": str(args.gold), "n_cv": len(items), "scores": score(items, preds)}
    (args.gold.parent / "e2e_scores.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for b, fs in res["scores"].items():
        print(b, {f: v.get("F1", v.get("accuracy")) for f, v in fs.items()})


if __name__ == "__main__":
    main()
