"""Time the extraction pipeline per input branch (PDF rules, DOCX rules, image YOLO+OCR) and per stage.

    python -m scripts.time_branches          # -> outputs/timing/<date>/timing.json

Samples (fixed, from the v5 test split): 10 text-layer PDFs, 10 image CVs (data/raw/cv_moi), the 3 DOCX test files.
Stages: layout (rules, or YOLO for images), ocr (images only), ner. One warm-up file per branch is not timed.
"""
from __future__ import annotations

import csv
import json
import platform
import statistics
from datetime import date
from pathlib import Path

import torch

from config import NER_WEIGHTS
from cvparse.structure import CVExtractor
from ner.predict import NerPredictor

ROOT = Path(__file__).resolve().parents[1]
N = 10


def samples() -> dict[str, list[Path]]:
    test = json.loads((ROOT / "data/processed/yolo/v5/split.json").read_text(encoding="utf-8"))["cv"]["test"]
    nums = sorted(int(c.split("_")[1]) for c in test)
    img_of = {r["cv"]: r["file_goc"] for r in csv.DictReader(open(ROOT / "data/raw/cv_moi/ma_cv.csv", encoding="utf-8"))}
    pdf = [ROOT / f"data/raw/cv/CV_{n}.pdf" for n in nums if (ROOT / f"data/raw/cv/CV_{n}.pdf").exists()]
    img = [ROOT / "data/raw/cv_moi" / img_of[f"CV_{n}"] for n in nums if f"CV_{n}" in img_of]
    docx = sorted((ROOT / "outputs/tests/docx_test").glob("*.docx"))
    return {"pdf": pdf[:N + 1], "image": img[:N + 1], "docx": [docx[0], *docx]}  # first file = warm-up


def main() -> None:
    ext = CVExtractor(NerPredictor(NER_WEIGHTS))
    last = {}
    run = ext.pipeline.run  # capture YOLO vs OCR split of the image branch

    def timed_run(*a, **k):
        res = run(*a, **k)
        last.update(res.timings)
        return res
    ext.pipeline.run = timed_run

    rows = []
    for branch, files in samples().items():
        for i, p in enumerate(files):
            last.clear()
            rec = ext.extract(p)
            t = rec["timings_sec"]
            row = {"branch": branch, "file": p.name, "source": rec["layout_source"], "warmup": i == 0,
                   "layout": last.get("layout", t["layout"]), "ocr": last.get("extract", 0.0),
                   "ner": t["ner"], "total": t["total"]}
            rows.append(row)
            print(row, flush=True)
    summary = {}
    for branch in ("pdf", "docx", "image"):
        rs = [r for r in rows if r["branch"] == branch and not r["warmup"]]
        summary[branch] = {"n": len(rs), **{k: round(statistics.mean(r[k] for r in rs), 3)
                                            for k in ("layout", "ocr", "ner", "total")}}
    out = ROOT / "outputs/timing" / str(date.today())
    out.mkdir(parents=True, exist_ok=True)
    env = {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "cpu": platform.processor(), "torch": torch.__version__}
    (out / "timing.json").write_text(json.dumps({"env": env, "summary": summary, "rows": rows},
                                                ensure_ascii=False, indent=1), encoding="utf-8")
    for b, s in summary.items():
        print(b, s)


if __name__ == "__main__":
    main()
