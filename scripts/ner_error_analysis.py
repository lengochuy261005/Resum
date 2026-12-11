"""Error analysis of a trained NER checkpoint on a pre-split task file.

    python scripts/ner_error_analysis.py --ckpt experiments/ner/phobert_crf_merged_20261206/best.pt \
        --tasks data/processed/ner/v1/test_real.json --out outputs/ner/error_analysis/test_real

Each gold/predicted entity pair is put in one bucket:
  correct       exact span + type
  wrong_type    exact span, other type
  boundary      overlapping span, same type
  both          overlapping span, other type
  missed        gold entity with no overlapping prediction
  spurious      prediction with no overlapping gold entity
Writes summary.json (bucket counts per type + type confusion) and errors.tsv (one row per error).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ner.data import task_examples  # noqa: E402
from ner.metrics import spans  # noqa: E402
from ner.predict import NerPredictor  # noqa: E402


def classify(gold: set, pred: set) -> list[tuple[str, tuple | None, tuple | None]]:
    """-> [(bucket, gold_span, pred_span)] for every gold and predicted entity."""
    out, used = [], set()
    for g in sorted(gold):
        if g in pred:
            out.append(("correct", g, g))
            used.add(g)
            continue
        over = [p for p in pred if p[0] < g[1] and g[0] < p[1]]
        same = [p for p in over if p[:2] == g[:2]]
        if same:
            out.append(("wrong_type", g, same[0]))
        elif over:
            p = max(over, key=lambda p: min(p[1], g[1]) - max(p[0], g[0]))
            out.append(("boundary" if p[2] == g[2] else "both", g, p))
        else:
            out.append(("missed", g, None))
        used.update(over)
    out += [("spurious", None, p) for p in sorted(pred - used)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    pred_model = NerPredictor(args.ckpt)
    tasks = json.loads(args.tasks.read_text(encoding="utf-8"))
    buckets: dict[str, Counter] = defaultdict(Counter)
    confusion: Counter = Counter()
    rows = ["cv\tsection\tbucket\tgold_type\tgold_text\tpred_type\tpred_text"]
    for task in tasks:
        for ex in task_examples(task):
            text = " ".join(ex.words)  # words re-joined; TOKEN_RE splits them back identically
            got = pred_model.predict(text, [(0, len(text), ex.section)])
            # char spans -> word spans
            starts, pos = [], 0
            for w in ex.words:
                starts.append(pos)
                pos += len(w) + 1
            first = {s: i for i, s in enumerate(starts)}
            last = {s + len(w): i for i, (s, w) in enumerate(zip(starts, ex.words, strict=True))}
            pred = {(first[a], last[b] + 1, t) for a, b, t in got if a in first and b in last}
            gold = spans(ex.tags)
            for bucket, g, p in classify(gold, pred):
                typ = (g or p)[2]
                buckets[typ][bucket] += 1
                if g and p:
                    confusion[(g[2], p[2])] += 1
                if bucket != "correct":
                    gt = " ".join(ex.words[g[0]:g[1]]) if g else ""
                    pt = " ".join(ex.words[p[0]:p[1]]) if p else ""
                    rows.append(f"{ex.cv}\t{ex.section}\t{bucket}\t{g[2] if g else ''}\t{gt}\t"
                                f"{p[2] if p else ''}\t{pt}")
    total = Counter()
    for c in buckets.values():
        total.update(c)
    summary = {"ckpt": str(args.ckpt), "tasks": str(args.tasks),
               "buckets": {t: dict(c) for t, c in sorted(buckets.items())}, "total": dict(total),
               "confusion": {f"{g}->{p}": n for (g, p), n in confusion.most_common() if g != p}}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.out / "errors.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
