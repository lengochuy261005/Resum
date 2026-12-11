"""Figures for CV-JD matching (match/jd.py): JDs are plain text, CVs come from cvparse records.

    python scripts/plot_match.py [--records outputs/records/records_weak_2026-10-31.jsonl]

outputs/figures/match/
  heatmap.png        score of the best CVs (top-3 of each JD) against every sample JD
  components_<jd>.png  stacked weighted components (semantic, skills, years, degree) of the top-10 CVs
  scores.csv         every CV x JD score with its components
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from match.jd import OUT_DIR, Matcher  # noqa: E402

PARTS = [("semantic", "Ngữ nghĩa (E5)", "#4363d8"), ("skills", "Kỹ năng", "#3cb44b"),
         ("years", "Số năm KN", "#f58231"), ("degree", "Bằng cấp", "#911eb4")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=Path, default=ROOT / "outputs/records/records_weak_2026-10-31.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/figures/match")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    m = Matcher(args.records, cache_dir=OUT_DIR)
    w = m.cfg["weights"]
    jds = sorted((ROOT / "data/external/jd_samples").glob("*.txt"))
    res = {}
    for p in jds:
        jd, ranked = m.run(p.stem, p.read_text(encoding="utf-8"), top=None)
        res[p.stem] = (jd, ranked)

    with open(args.out / "scores.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["jd", "cv", "score", *[k for k, _, _ in PARTS], "cosine"])
        for name, (_, ranked) in res.items():
            for r in ranked:
                wr.writerow([name, r.cv, r.score, *[r.parts[k] for k, _, _ in PARTS], r.parts["cosine"]])

    # heatmap: rows = top-3 CVs of each JD, columns = JDs
    short = {n: jd.title if len(jd.title) <= 28 else jd.title[:27] + "…" for n, (jd, _) in res.items()}
    rows = list(dict.fromkeys(r.cv for _, ranked in res.values() for r in ranked[:3]))
    score = {(n, r.cv): r.score for n, (_, ranked) in res.items() for r in ranked}
    M = np.array([[score[(n, cv)] for n in res] for cv in rows])
    fig, ax = plt.subplots(figsize=(1.6 * len(res) + 2, 0.42 * len(rows) + 1.6))
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(res)), [short[n] for n in res], rotation=20, ha="right")
    ax.set_yticks(range(len(rows)), [cv.replace(".pdf", "") for cv in rows])
    for i in range(len(rows)):
        for j in range(len(res)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if M[i, j] > 0.6 else "black")
    fig.colorbar(im, ax=ax, label="Điểm khớp CV–JD")
    ax.set_title("Điểm khớp của các CV tốt nhất với từng JD")
    fig.tight_layout()
    fig.savefig(args.out / "heatmap.png", dpi=160)
    plt.close(fig)

    # stacked components per JD
    for n, (jd, ranked) in res.items():
        top = ranked[:10][::-1]
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        left = np.zeros(len(top))
        for k, label, col in PARTS:
            v = np.array([w[k] * r.parts[k] for r in top])
            ax.barh(range(len(top)), v, left=left, color=col, label=f"{label} ×{w[k]}")
            left += v
        ax.set_yticks(range(len(top)), [r.cv.replace(".pdf", "") for r in top])
        ax.set_xlim(0, 1)
        ax.set_xlabel("Điểm = Σ trọng số × thành phần")
        ax.set_title(f"Top 10 CV cho JD: {jd.title[:60]}", fontsize=10)
        ax.legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        fig.savefig(args.out / f"components_{n}.png", dpi=160)
        plt.close(fig)
    print(f"{len(jds)} JD x {len(m.cvs)} CV -> {args.out}")


if __name__ == "__main__":
    main()
