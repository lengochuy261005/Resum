"""Score a NER checkpoint on one or more pre-split task files (strict entity P/R/F1).

    python scripts/ner_eval.py --ckpt experiments/ner/v2_phobert_crf_s42/best.pt \
        --tasks data/processed/ner/v2/test.json data/processed/ner/v2/test_real.json --out outputs/ner/eval/x.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ner.data import NerDataset, task_examples  # noqa: E402
from ner.metrics import prf  # noqa: E402
from ner.predict import NerPredictor  # noqa: E402


@torch.no_grad()
def evaluate(ckpt_path: Path, task_files: list[Path], device: str | None = None) -> dict:
    p = NerPredictor(ckpt_path, device)  # same checkpoint loading as the app
    label2id = {t: i for i, t in enumerate(p.labels)}
    out = {}
    for f in task_files:
        ex = [e for t in json.loads(Path(f).read_text(encoding="utf-8")) for e in task_examples(t)]
        ds = NerDataset(ex, p.tok, label2id, p.max_len, use_section=p.use_section)
        gold, pred = [], []
        for batch in DataLoader(ds, batch_size=16, collate_fn=p.collate):
            batch = {k: v.to(p.device) for k, v in batch.items()}
            for row, t, m in zip(p.model.decode(batch), batch["tags"], batch["word_mask"], strict=True):
                gold.append([p.labels[i] for i in t[m].tolist()])
                pred.append([p.labels[i] for i in row])
        out[str(f)] = prf(gold, pred)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--tasks", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--device")
    args = ap.parse_args()
    res = evaluate(args.ckpt, args.tasks, args.device)
    for f, r in res.items():
        print(f"{f}: micro F1 {100 * r['micro']['f1']:.1f} (n={r['micro']['support']})")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"ckpt": str(args.ckpt), "results": res}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
