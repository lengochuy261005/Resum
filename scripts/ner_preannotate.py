"""Pre-annotate real image CVs for the NER project in Label Studio (OCR + YOLO sections + current NER model).

    python -m scripts.ner_preannotate --n 80     # -> outputs/ner_preannotate/<date>/tasks.json

CVs: data/raw/cv_moi via ma_cv.csv (CV_336+), shuffled with a fixed seed; template CVs (placeholder names,
"reallygreatsite", lorem ipsum) and CVs with little text are skipped. Import tasks.json into the NER project
(ner/label_config.xml): sections and entities arrive as predictions to review, not as annotations.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from datetime import date
from pathlib import Path

from config import NER_WEIGHTS
from cvparse.structure import CVExtractor
from ner.predict import NerPredictor

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_MARKERS = ("nguyễn văn a", "nguyen van a", "reallygreatsite", "lorem ipsum", "your name", "họ và tên của bạn")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-chars", type=int, default=400)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/ner_preannotate" / str(date.today()))
    args = ap.parse_args()

    rows = list(csv.DictReader(open(ROOT / "data/raw/cv_moi/ma_cv.csv", encoding="utf-8")))
    random.Random(args.seed).shuffle(rows)
    ext, ner = CVExtractor(), NerPredictor(NER_WEIGHTS)
    tasks, skipped = [], []
    for r in rows:
        if len(tasks) >= args.n:
            break
        try:
            text, secs, _ = ext.sections(ROOT / "data/raw/cv_moi" / r["file_goc"])
        except Exception as e:  # noqa: BLE001 - one unreadable image must not stop the batch
            skipped.append((r["cv"], f"error: {e}"))
            continue
        low = text.lower()
        if len(text) < args.min_chars or any(m in low for m in TEMPLATE_MARKERS):
            skipped.append((r["cv"], "template/short"))
            continue
        spans = ner.predict(text, secs)
        res = [{"from_name": name, "to_name": "text", "type": "labels",
                "value": {"start": s, "end": e, "text": text[s:e], "labels": [lab]}}
               for name, items in (("section", secs), ("label", spans)) for s, e, lab in items]
        tasks.append({"data": {"cv": r["cv"], "file": r["file_goc"], "text": text, "sections": [list(s) for s in secs]},
                      "predictions": [{"model_version": f"ner:{NER_WEIGHTS.name}+yolo_v5", "result": res}]})
        print(f"[{len(tasks)}/{args.n}] {r['cv']}: {len(spans)} entities", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "tasks.json").write_text(json.dumps(tasks, ensure_ascii=False, indent=1), encoding="utf-8")
    (args.out / "skipped.json").write_text(json.dumps(skipped, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(tasks)} tasks, {len(skipped)} skipped -> {args.out / 'tasks.json'}")


if __name__ == "__main__":
    main()
