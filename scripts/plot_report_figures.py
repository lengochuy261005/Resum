"""Vẽ lại các biểu đồ số liệu của báo cáo khóa luận theo chuẩn ấn phẩm (bản tối ưu 06/12/2026).

    python scripts/plot_report_figures.py [--root D:\\Final] [--out outputs/figures/report]

Đọc dữ liệu gốc (chỉ đọc), không đụng tới model:
  data/processed/yolo/v1/stats.csv                       -> hinh_4_1_phan_bo_nhan
  experiments/cv_layout_yolo_v2/results.csv           -> hinh_4_2_duong_cong_yolo
  outputs/layout_experiments/2026-10-16/results.md -> hinh_5_1_macro_f1_ci, hinh_5_2_f1_theo_lop
  outputs/figures/match/scores.csv (+ data/external/jd_samples/*.txt, outputs/match/jd_*.json)
                                               -> hinh_5_4_heatmap_cv_jd, thanh_phan_diem_<jd>
Mỗi hình xuất .png (300 dpi), .pdf và .svg, kích thước bằng đúng khổ in trong Word
(rộng 16 cm = bề rộng vùng chữ A4), chữ 8 pt, số thập phân dùng dấu phẩy.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402

# ---------------------------------------------------------------- style chung
W_FULL = 6.3   # inch, = 16 cm vùng chữ A4
INK = "#222222"
MUTED = "#8a8a8a"
GRID = "#e3e3e3"
# Okabe–Ito: phân biệt được với người mù màu, in đen trắng vẫn khác độ sáng
C_RULE, C_ML, C_HYB, C_YOLO = "#0072B2", "#009E73", "#D55E00", "#7a7a7a"
C_TRAIN, C_VAL, C_TEST = "#1f4e79", "#6fa3d6", "#E69F00"

RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": "#555555", "axes.linewidth": 0.6, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 4, "ytick.major.pad": 4,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "svg.fonttype": "none", "pdf.fonttype": 42,
    "savefig.dpi": 300, "figure.dpi": 100,
}


def vn(x: float, nd: int = 1) -> str:
    """Số kiểu Việt Nam: dấu phẩy thập phân."""
    return f"{x:.{nd}f}".replace(".", ",")


def vn_fmt(nd: int):
    return FuncFormatter(lambda v, _: vn(v, nd))


def grid(ax, axis):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID, linewidth=0.6)


def save(fig, out: Path, name: str):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out / f"{name}.{ext}", facecolor="white")
    plt.close(fig)
    print("  ->", name)


def panel_tag(ax, s):
    ax.text(0, 1.02, s, transform=ax.transAxes, ha="left", va="bottom", fontweight="bold")


# ---------------------------------------------------------------- Hình 4.1
def fig_label_distribution(root: Path, out: Path):
    rows = [r for r in csv.DictReader(open(root / "data/processed/yolo/v1/stats.csv", encoding="utf-8")) if r["class_id"]]
    rows.sort(key=lambda r: int(r["total"]))  # nhỏ ở dưới, lớn ở trên
    names = [r["class"] for r in rows]
    tr, va, te = (np.array([int(r[k]) for r in rows]) for k in ("train", "val", "test"))
    tot = tr + va + te
    y = np.arange(len(rows))

    fig, ax = plt.subplots(figsize=(W_FULL, 3.1), layout="constrained")
    ax.barh(y, tr, color=C_TRAIN, height=0.68, label="train")
    ax.barh(y, va, left=tr, color=C_VAL, height=0.68, label="val")
    ax.barh(y, te, left=tr + va, color=C_TEST, height=0.68, label="test")
    for yi, t, a, b, c in zip(y, tot, tr, va, te):
        ax.text(t + 3, yi, f"{t}", va="center", ha="left", fontsize=7.5, fontweight="bold")
        ax.text(t + 3 + 7 * len(str(t)), yi, f"({a} / {b} / {c})", va="center", ha="left",
                fontsize=6.8, color=MUTED)
    ax.set_yticks(y, names)
    ax.set_xlim(0, 330)
    ax.set_xlabel("Số box nhãn")
    ax.spines["left"].set_visible(False)
    grid(ax, "x")
    # vùng lớp hiếm (< 100 box)
    rare = int(np.sum(tot < 100))
    ax.axhspan(-0.5, rare - 0.5, color="#f4f4f4", zorder=0)
    ax.text(325, rare - 0.75, "lớp hiếm (< 100 box)", ha="right", va="top", fontsize=7, color=MUTED, style="italic")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 0.04), ncols=3, handlelength=1.2, columnspacing=1.0)
    ax.text(325, 1.1, "số đậm: tổng; trong ngoặc: train / val / test", ha="right", va="center",
            fontsize=6.8, color=MUTED)
    save(fig, out, "hinh_4_1_phan_bo_nhan")


# ---------------------------------------------------------------- Hình 4.2
def _smooth(v, k=9):
    """Trung vị trượt (cửa sổ k, căn giữa): giữ xu hướng, không bị các gai lẻ kéo lệch."""
    v = np.asarray(v, float)
    p = k // 2
    pad = np.pad(v, p, mode="edge")
    return np.array([np.median(pad[i:i + k]) for i in range(len(v))])


def fig_yolo_curves(root: Path, out: Path):
    with open(root / "experiments/cv_layout_yolo_v2/results.csv", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        data = {k.strip(): [] for k in rd.fieldnames}
        for r in rd:
            for k, v in r.items():
                data[k.strip()].append(float(v))
    d = {k: np.array(v) for k, v in data.items()}
    ep = d["epoch"]
    fit = 0.1 * d["metrics/mAP50(B)"] + 0.9 * d["metrics/mAP50-95(B)"]
    best = int(ep[np.argmax(fit)])
    bi = int(np.argmax(fit))

    fig, axs = plt.subplots(1, 3, figsize=(W_FULL, 2.25), layout="constrained")
    specs = [
        (axs[0], "(a) Box loss", [("train/box_loss", "train", C_TRAIN), ("val/box_loss", "val", C_TEST)], (0, 4)),
        (axs[1], "(b) Classification loss", [("train/cls_loss", "train", C_TRAIN), ("val/cls_loss", "val", C_TEST)], (0, 5)),
        (axs[2], "(c) Độ đo trên tập val", [("metrics/mAP50(B)", "mAP@0,5", C_RULE),
                                           ("metrics/mAP50-95(B)", "mAP@0,5:0,95", C_HYB)], (0, 0.8)),
    ]
    for ax, title, series, ylim in specs:
        for key, lab, col in series:
            raw = d[key]
            ax.plot(ep, raw, color=col, lw=0.5, alpha=0.28, clip_on=True)
            sm = _smooth(raw)
            ax.plot(ep, sm, color=col, lw=1.3)
            ax.text(ep[-1] + 4, sm[-1], lab, color=col, fontsize=7, va="center", ha="left", clip_on=False)
        ax.axvline(best, color=MUTED, lw=0.6, ls=(0, (3, 2)))
        ax.set_ylim(*ylim)
        ax.set_xlim(0, 300)
        ax.xaxis.set_major_locator(MultipleLocator(100))
        ax.set_xlabel("epoch")
        grid(ax, "y")
        panel_tag(ax, title)
    axs[2].yaxis.set_major_formatter(vn_fmt(1))
    # giá trị tại epoch tốt nhất
    for key, col in (("metrics/mAP50(B)", C_RULE), ("metrics/mAP50-95(B)", C_HYB)):
        v = d[key][bi]
        axs[2].plot(best, v, "o", ms=3.2, color=col, zorder=5)
        axs[2].annotate(vn(v, 3), (best, v), xytext=(-5, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=6.8, color=col,
                        bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
    axs[0].text(best - 4, 3.85, f"best: epoch {best}", ha="right", va="top", fontsize=6.8, color=MUTED)
    for ax in axs[:2]:
        ax.yaxis.set_major_locator(MultipleLocator(1))
    # chừa chỗ cho nhãn cuối đường
    fig.get_layout_engine().set(w_pad=0.12)
    save(fig, out, "hinh_4_2_duong_cong_yolo")


# ---------------------------------------------------------------- bảng kết quả 16/10
def _read_results_md(path: Path):
    txt = path.read_text(encoding="utf-8")
    main, per_cls = {}, {}
    sec = None
    for line in txt.splitlines():
        if line.startswith("## Per-class"):
            sec = "cls"
        if not line.startswith("|") or "---" in line:
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells[0] in ("method", "class"):
            hdr = cells
            continue
        if sec is None:
            def ci(s):
                m = re.match(r"([\d.]+) \[([\d.]+), ([\d.]+)\]", s)
                return tuple(float(x) for x in m.groups())
            main[cells[0]] = {"val": ci(cells[1]), "test": ci(cells[4])}
        else:
            per_cls[cells[0]] = {"support": int(cells[1]),
                                 **{h: float(c) for h, c in zip(hdr[2:], cells[2:])}}
    return main, per_cls


METHODS = [  # (khóa trong results.md, nhãn, màu, nhóm)
    ("rules", "Bộ luật (A)", C_RULE, "rule"),
    ("logreg_gt+rule", "LogReg, nhãn tay + luật", C_ML, "ml"),
    ("mlp_gt+rule", "MLP, nhãn tay + luật", C_ML, "ml"),
    ("gru_gt+rule", "BiGRU, nhãn tay + luật", C_ML, "ml"),
    ("mlp_gt-rule", "MLP, nhãn tay − luật", C_ML, "ml"),
    ("gru_gt-rule", "BiGRU, nhãn tay − luật", C_ML, "ml"),
    ("mlp_weak-rule", "MLP, nhãn yếu", C_ML, "ml"),
    ("gru_weak-rule", "BiGRU, nhãn yếu", C_ML, "ml"),
    ("hybrid", "Lai (luật + BiGRU)", C_HYB, "hyb"),
    ("yolo", "YOLO11s v2", C_YOLO, "yolo"),
]


# ---------------------------------------------------------------- Hình 5.1
def fig_macro_f1(root: Path, out: Path):
    main, _ = _read_results_md(root / "outputs/layout_experiments/2026-10-16/results.md")
    n = len(METHODS)
    y = np.arange(n)[::-1]
    fig, axs = plt.subplots(1, 2, figsize=(W_FULL, 3.0), sharey=True, layout="constrained")
    for ax, split, title in ((axs[0], "val", "(a) Tập val"), (axs[1], "test", "(b) Tập test")):
        ref = main["rules"][split][0]
        ax.axvline(ref, color=C_RULE, lw=0.7, ls=(0, (3, 2)), zorder=1)
        for yi, (k, lab, col, grp) in zip(y, METHODS):
            m, lo, hi = main[k][split]
            ax.hlines(yi, lo, hi, color=col, lw=1.4, zorder=2)
            ax.plot(m, yi, "o", ms=5, color=col, mec="white", mew=0.8, zorder=3)
            ax.text(hi + 1.2, yi, vn(m), va="center", ha="left", fontsize=7,
                    fontweight="bold" if grp != "ml" else "normal", color=col if grp != "ml" else INK)
        # tách nhóm phương pháp
        for b in (n - 1.5, 1.5, 0.5):
            ax.axhline(b, color=GRID, lw=0.6, zorder=0)
        ax.set_xlim(40, 100)
        ax.xaxis.set_major_locator(MultipleLocator(10))
        ax.set_xlabel("Macro-F1 (%)")
        ax.spines["left"].set_visible(False)
        grid(ax, "x")
        panel_tag(ax, title)
    axs[0].set_yticks(y, [m[1] for m in METHODS])
    axs[0].set_ylim(-0.6, n - 0.4)
    handles = [Line2D([], [], color=c, marker="o", lw=1.4, ms=4.5, mec="white", label=l)
               for c, l in ((C_RULE, "Bộ luật"), (C_ML, "Phân loại dòng (học máy)"), (C_HYB, "Lai"),
                            (C_YOLO, "YOLO"))]
    handles.append(Line2D([], [], color=C_RULE, lw=0.7, ls=(0, (3, 2)), label="mức của bộ luật"))
    fig.legend(handles=handles, loc="outside lower center", ncols=5, handlelength=1.6, columnspacing=1.2)
    save(fig, out, "hinh_5_1_macro_f1_ci")


# ---------------------------------------------------------------- Hình 5.2
def fig_per_class(root: Path, out: Path):
    _, pc = _read_results_md(root / "outputs/layout_experiments/2026-10-16/results.md")
    sel = [("rules", "Bộ luật", C_RULE, "o"), ("gru_gt+rule", "BiGRU (nhãn tay + luật)", C_ML, "s"),
           ("hybrid", "Lai", C_HYB, "D"), ("yolo", "YOLO11s v2", C_YOLO, "^")]
    classes = sorted(pc, key=lambda c: pc[c]["support"])  # nhiều dòng nhất ở trên
    y = np.arange(len(classes))
    fig, ax = plt.subplots(figsize=(W_FULL, 3.6), layout="constrained")
    for yi, c in zip(y, classes):
        vals = [pc[c][k] for k, *_ in sel]
        ax.hlines(yi, min(vals), max(vals), color="#cfcfcf", lw=2.2, zorder=1)
    for i, (k, lab, col, mk) in enumerate(sel):
        off = (1.5 - i) * 0.17  # lệch nhẹ theo hàng để điểm trùng giá trị không che nhau
        ax.scatter([pc[c][k] for c in classes], y + off, s=22, marker=mk, color=col,
                   edgecolor="white", linewidth=0.6, zorder=3 + (k == "hybrid"), label=lab)
    ax.set_yticks(y, [f"{c}  (n={pc[c]['support']})" for c in classes])
    ax.set_xlim(-2, 102)
    ax.xaxis.set_major_locator(MultipleLocator(20))
    ax.set_xlabel("F1 trên tập test (%)")
    ax.spines["left"].set_visible(False)
    grid(ax, "x")
    for yi in y:
        ax.axhline(yi, color="#f2f2f2", lw=0.5, zorder=0)
    fig.legend(loc="outside upper center", ncols=4, handletextpad=0.3, columnspacing=1.4)
    save(fig, out, "hinh_5_2_f1_theo_lop")


# ---------------------------------------------------------------- JD helpers
def _jd_titles(root: Path, names):
    t = {}
    for n in names:
        p = root / "data/external/jd_samples" / f"{n}.txt"
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip() and not line.startswith("#"):
                    t[n] = line.strip()
                    break
        t.setdefault(n, n)
    return t


def _scores(root: Path):
    rows = list(csv.DictReader(open(root / "outputs/figures/match/scores.csv", encoding="utf-8")))
    jds = list(dict.fromkeys(r["jd"] for r in rows))
    by = {j: sorted((r for r in rows if r["jd"] == j), key=lambda r: -float(r["score"])) for j in jds}
    return jds, by


# ---------------------------------------------------------------- Hình 5.4
def fig_heatmap(root: Path, out: Path):
    jds, by = _scores(root)
    titles = _jd_titles(root, jds)
    score = {(r["jd"], r["cv"]): float(r["score"]) for j in jds for r in by[j]}
    rows, owner = [], {}
    for j in jds:
        for r in by[j][:3]:
            if r["cv"] not in owner:
                rows.append(r["cv"])
                owner[r["cv"]] = j
    M = np.array([[score[(j, cv)] for j in jds] for cv in rows])

    fig, ax = plt.subplots(figsize=(W_FULL, 4.6), layout="constrained")
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(np.arange(len(jds)), [textwrap.fill(titles[j], 19) for j in jds])
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(rows)), [cv.replace(".pdf", "") for cv in rows])
    ax.set_xticks(np.arange(-0.5, len(jds)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(which="minor", color="white", lw=1.2)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for i, cv in enumerate(rows):
        for jx, j in enumerate(jds):
            v = M[i, jx]
            own = owner[cv] == j
            ax.text(jx, i, vn(v, 2), ha="center", va="center", fontsize=7.2,
                    fontweight="bold" if own else "normal",
                    color="white" if v > 0.58 else INK)
    # ranh giới nhóm top-3 của từng JD
    cur = None
    for i, cv in enumerate(rows):
        if cur is not None and owner[cv] != cur:
            ax.axhline(i - 0.5, color="#555555", lw=0.8)
        cur = owner[cv]
    cb = fig.colorbar(im, ax=ax, shrink=0.6, aspect=25, pad=0.02)
    cb.set_label("Điểm khớp CV–JD")
    cb.ax.yaxis.set_major_formatter(vn_fmt(1))
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0)
    save(fig, out, "hinh_5_4_heatmap_cv_jd")


# ---------------------------------------------------------------- thành phần điểm
def fig_components(root: Path, out: Path, top_n: int = 10):
    jds, by = _scores(root)
    titles = _jd_titles(root, jds)
    w = {"semantic": 0.45, "skills": 0.35, "years": 0.12, "degree": 0.08}
    js = sorted((root / "outputs/match").glob("jd_*.json"))
    if js:
        w = json.loads(js[0].read_text(encoding="utf-8"))["config"]["weights"]
    parts = [("semantic", "Ngữ nghĩa (E5)", "#0072B2"), ("skills", "Kỹ năng", "#009E73"),
             ("years", "Số năm KN", "#E69F00"), ("degree", "Bằng cấp", "#CC79A7")]
    for j in jds:
        top = by[j][:top_n][::-1]
        y = np.arange(len(top))
        fig, ax = plt.subplots(figsize=(W_FULL, 3.0), layout="constrained")
        left = np.zeros(len(top))
        for k, lab, col in parts:
            v = np.array([w[k] * float(r[k]) for r in top])
            ax.barh(y, v, left=left, color=col, height=0.7, edgecolor="white", linewidth=0.6,
                    label=f"{lab} (×{vn(w[k], 2)})")
            left += v
        for yi, r in zip(y, top):
            ax.text(float(r["score"]) + 0.008, yi, vn(float(r["score"]), 3), va="center", fontsize=7)
        ax.set_yticks(y, [r["cv"].replace(".pdf", "") for r in top])
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(vn_fmt(1))
        ax.set_xlabel("Điểm khớp = Σ trọng số × điểm thành phần (tối đa 1)")
        ax.spines["left"].set_visible(False)
        grid(ax, "x")
        ax.set_title(f"Top {top_n} CV cho JD “{titles[j]}”", loc="left", fontweight="bold")
        fig.legend(loc="outside lower center", ncols=4, handlelength=1.1, columnspacing=1.2)
        save(fig, out, f"thanh_phan_diem_{j}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    out = a.out or a.root / "outputs/figures/report"
    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(RC):
        fig_label_distribution(a.root, out)
        fig_yolo_curves(a.root, out)
        fig_macro_f1(a.root, out)
        fig_per_class(a.root, out)
        fig_heatmap(a.root, out)
        fig_components(a.root, out)


if __name__ == "__main__":
    main()
