"""Hand audit of the projected line labels (YOLO GT boxes -> PDF lines).

The line-level GT used by eval_pdf_rules / line_classifier is projected from YOLO boxes, so it carries
projection noise. This script samples CVs, exports their lines for hand correction, then measures
how far the projected GT (and the rules) are from the hand labels.

    python -m training.audit_labels export            # -> outputs/audit/audit.csv (edit column gt_tay)
    python -m training.audit_labels score             # -> outputs/audit/audit_score.json

gt_tay is pre-filled with gt_chieu: only fix the wrong rows. Leave gt_tay empty to skip a row.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

from training.layout_lines import LABELS, ROOT, load_split

COLS = ["cv", "split", "page", "line", "text", "rule", "gt_chieu", "gt_tay"]


def export(args) -> None:
    rng = random.Random(args.seed)
    docs = [(s, d) for s in args.splits for d in load_split(s)]
    picked = sorted(rng.sample(docs, min(args.n, len(docs))), key=lambda x: (x[0], int(x[1].cv.split("_")[1])))
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "audit.csv"
    if path.exists() and not args.force:
        raise SystemExit(f"{path} exists (it may hold hand labels); use --force to overwrite")
    n = 0
    with path.open("w", encoding="utf-8-sig", newline="") as f:  # utf-8-sig: Excel opens Vietnamese correctly
        w = csv.writer(f)
        w.writerow(COLS)
        for split, d in picked:
            for i, ln in enumerate(d.lines):
                if ln.page in d.labelled_pages:
                    w.writerow([d.cv, split, ln.page + 1, i, ln.text, ln.rule, ln.gt or "", ln.gt or ""])
                    n += 1
    print(f"{len(picked)} CVs, {n} lines -> {path}")
    print("Labels:", ", ".join(LABELS))


def score(args) -> None:
    rows = list(csv.DictReader((args.out / "audit.csv").open(encoding="utf-8-sig")))
    bad = sorted({r["gt_tay"] for r in rows if r["gt_tay"]} - set(LABELS))
    if bad:
        raise SystemExit(f"unknown labels in gt_tay: {bad}")
    rows = [r for r in rows if r["gt_tay"]]
    proj = [r for r in rows if r["gt_chieu"]]
    agree = sum(r["gt_chieu"] == r["gt_tay"] for r in proj)
    out = {
        "n_cv": len({r["cv"] for r in rows}),
        "n_lines": len(rows),
        "projected_vs_hand_acc": agree / max(len(proj), 1),
        "lines_without_projected_gt": len(rows) - len(proj),
        "rules_vs_hand_acc": sum(r["rule"] == r["gt_tay"] for r in rows) / max(len(rows), 1),
        "rules_vs_projected_acc": sum(r["rule"] == r["gt_chieu"] for r in proj) / max(len(proj), 1),
        "top_confusions_projected_to_hand": Counter(
            f'{r["gt_chieu"]}->{r["gt_tay"]}' for r in proj if r["gt_chieu"] != r["gt_tay"]).most_common(10),
    }
    (args.out / "audit_score.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "score"])
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/audit")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    export(args) if args.cmd == "export" else score(args)


if __name__ == "__main__":
    main()
