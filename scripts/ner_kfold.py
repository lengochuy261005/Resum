"""5-fold cross-validation of the NER model over the real CVs (data["real_cv"]) of data/processed/ner/v2.

    python -m scripts.ner_kfold                 # build folds, train one model per fold, summarize
    python -m scripts.ner_kfold --wseg          # same folds, PhoBERT reads VnCoreNLP-segmented words
    python -m scripts.ner_kfold --summary-only

Each fold: test_real = 1/5 of the real CVs (split by CV, seed 42); train = every template CV of v2/train.json
plus the other real CVs; test = v2/test.json (templates, unchanged). Same hyper-parameters as the 06/12 runs.
Folds -> data/processed/ner/v2_kfold/fold<k>/, runs -> experiments/ner/kfold_s<seed>/fold<k>/,
summary -> outputs/ner/kfold_<date>/summary.{json,md}. v2 itself is not modified.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/processed/ner/v2"
K = 5


def build_folds(seed: int) -> list[Path]:
    load = lambda n: json.loads((SRC / n).read_text(encoding="utf-8"))  # noqa: E731
    tasks = load("train.json") + load("test_real.json")
    real = sorted({t["data"]["cv"] for t in tasks if t["data"].get("real_cv")}, key=lambda c: int(c.split("_")[1]))
    random.Random(seed).shuffle(real)
    folds = [set(real[i::K]) for i in range(K)]
    dirs = []
    for k, held in enumerate(folds):
        d = ROOT / "data/processed/ner/v2_kfold" / f"fold{k}"
        d.mkdir(parents=True, exist_ok=True)
        for name, part in (("train.json", [t for t in tasks if t["data"]["cv"] not in held]),
                           ("test_real.json", [t for t in tasks if t["data"]["cv"] in held])):
            (d / name).write_text(json.dumps(part, ensure_ascii=False), encoding="utf-8")
        dirs.append(d)
        print(f"fold{k}: {len(held)} real CVs held out: {sorted(held, key=lambda c: int(c.split('_')[1]))}")
    assert sum(len(f) for f in folds) == len(real) and not set.intersection(*folds)
    return dirs


def summarize(run_root: Path, out: Path) -> None:
    per_fold = []
    for k in range(K):
        p = run_root / f"fold{k}" / "test_real_metrics.json"
        if p.exists():
            per_fold.append(json.loads(p.read_text(encoding="utf-8")))
    if not per_fold:
        print("no finished folds")
        return
    types = sorted(t for t in per_fold[0] if isinstance(per_fold[0][t], dict) and "f1" in per_fold[0][t]
                   and t not in ("micro", "macro"))
    ms = lambda xs: (round(100 * statistics.mean(xs), 1), round(100 * statistics.pstdev(xs), 1))  # noqa: E731
    summ = {"folds": len(per_fold), "micro_f1": ms([m["micro"]["f1"] for m in per_fold]),
            "macro_f1": ms([statistics.mean(m[t]["f1"] for t in types if m.get(t, {}).get("support")) for m in per_fold]),
            "per_type": {t: {"f1": ms([m[t]["f1"] for m in per_fold if t in m]),
                             "support": sum(m[t]["support"] for m in per_fold if t in m)} for t in types}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
    md = [f"# NER 5-fold trên CV thật ({summ['folds']} fold)", "",
          f"micro-F1 {summ['micro_f1'][0]} ± {summ['micro_f1'][1]}, macro-F1 {summ['macro_f1'][0]} ± {summ['macro_f1'][1]}", "",
          "| type | support (tổng) | F1 |", "|---|---|---|"]
    md += [f"| {t} | {v['support']} | {v['f1'][0]} ± {v['f1'][1]} |" for t, v in summ["per_type"].items()]
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--wseg", action="store_true")
    args = ap.parse_args()
    tag = "kfold_wseg" if args.wseg else "kfold"
    run_root = ROOT / "experiments/ner" / f"{tag}_s{args.seed}"
    if not args.summary_only:
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONIOENCODING": "utf-8",
               "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
        for k, d in enumerate(build_folds(args.seed)):
            out = run_root / f"fold{k}"
            if (out / "test_real_metrics.json").exists():
                continue
            out.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, "-m", "ner.train", "--train", str(d / "train.json"), "--test", str(SRC / "test.json"),
                   "--test-real", str(d / "test_real.json"), "--model", "vinai/phobert-base", "--batch", "8",
                   "--epochs", "20", "--patience", "5", "--seed", str(args.seed), "--out", str(out)] + (["--wseg"] if args.wseg else [])
            print(f"START fold{k}", flush=True)
            with open(out.parent / f"fold{k}.stdout.log", "w", encoding="utf-8") as log:
                subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    summarize(run_root, ROOT / "outputs/ner" / f"{tag}_{date.today()}")


if __name__ == "__main__":
    main()
