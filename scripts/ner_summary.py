"""Aggregate NER runs (experiments/ner/<prefix><config>_s<seed>) into mean ± std tables.

    python scripts/ner_summary.py --prefix v2_ --out outputs/ner/summary_20261206

Writes summary.json (per config: micro P/R/F1, macro F1, per-type F1, best epoch, all as
mean/std over seeds) and summary.md (tables for the report).
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def macro(m: dict) -> float:
    types = [k for k in m if k not in ("micro", "best_epoch")]
    return sum(m[t]["f1"] for t in types) / len(types)


def ms(v: list[float]) -> dict:
    return {"mean": st.mean(v), "std": st.stdev(v) if len(v) > 1 else 0.0, "n": len(v), "values": v}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=ROOT / "experiments/ner")
    ap.add_argument("--prefix", default="v2_")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    runs: dict[str, list[Path]] = defaultdict(list)
    for d in sorted(args.runs.glob(f"{args.prefix}*_s*")):
        if d.is_dir() and (d / "test_real_metrics.json").exists():
            runs[re.sub(r"_s\d+$", "", d.name[len(args.prefix):])].append(d)

    summary = {}
    for cfg, dirs in runs.items():
        row = {"seeds": [d.name for d in dirs]}
        for split in ("test", "test_real"):
            ms_ = [json.loads((d / f"{split}_metrics.json").read_text()) for d in dirs]
            types = sorted({t for m in ms_ for t in m if t not in ("micro", "best_epoch")})
            row[split] = {
                "micro_p": ms([m["micro"]["precision"] for m in ms_]),
                "micro_r": ms([m["micro"]["recall"] for m in ms_]),
                "micro_f1": ms([m["micro"]["f1"] for m in ms_]),
                "macro_f1": ms([macro(m) for m in ms_]),
                "support": ms_[0]["micro"]["support"],
                "per_type": {t: {"p": ms([m[t]["precision"] for m in ms_ if t in m]),
                                 "r": ms([m[t]["recall"] for m in ms_ if t in m]),
                                 "f1": ms([m[t]["f1"] for m in ms_ if t in m]),
                                 "support": next(m[t]["support"] for m in ms_ if t in m)} for t in types},
            }
        row["best_epoch"] = ms([json.loads((d / "test_metrics.json").read_text())["best_epoch"] for d in dirs])
        row["epochs_run"] = ms([sum(1 for _ in open(d / "log.jsonl")) for d in dirs])
        row["dev_f1"] = ms([max(json.loads(x)["dev"]["f1"] for x in open(d / "log.jsonl")) for d in dirs])
        summary[cfg] = row

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    pct = lambda d: f"{100 * d['mean']:.1f} ± {100 * d['std']:.1f}"  # noqa: E731
    lines = ["| config | seeds | dev F1 | test P | test R | test micro-F1 | test macro-F1 | real micro-F1 | real macro-F1 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for cfg, r in summary.items():
        lines.append(f"| {cfg} | {len(r['seeds'])} | {pct(r['dev_f1'])} | {pct(r['test']['micro_p'])} | "
                     f"{pct(r['test']['micro_r'])} | {pct(r['test']['micro_f1'])} | {pct(r['test']['macro_f1'])} | "
                     f"{pct(r['test_real']['micro_f1'])} | {pct(r['test_real']['macro_f1'])} |")
    main_cfg = "phobert_crf" if "phobert_crf" in summary else next(iter(summary))
    lines += ["", f"Per type ({main_cfg})", "", "| type | n test | P | R | F1 | n real | F1 real |", "|---|---|---|---|---|---|---|"]
    t, rr = summary[main_cfg]["test"]["per_type"], summary[main_cfg]["test_real"]["per_type"]
    for typ in t:
        real = f"{rr[typ]['support']} | {pct(rr[typ]['f1'])}" if typ in rr else "0 | –"
        lines.append(f"| {typ} | {t[typ]['support']} | {pct(t[typ]['p'])} | {pct(t[typ]['r'])} | {pct(t[typ]['f1'])} | {real} |")
    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
