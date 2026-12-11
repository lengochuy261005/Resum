"""Shrink every YOLO box to the ink it contains (dataset v5 -> v6). Source labels are never modified.

The ProjectGop export stores coordinates on a 0.5 % grid, so small boxes (JOB_TITLE ~2 % of the page high)
carry up to a quarter of their height as rounding slack; that slack is what IoU 0.75-0.95 punishes.

Per box: background = median colour of the box border; ink = pixels that differ from it by more than
--thresh (max over RGB channels); the box becomes the bounding box of the ink rows/columns plus --pad
(fraction of page width), clipped to the original box. A box is only ever shrunk, and kept as is when it
holds almost no ink. Images are hard-linked (copied when linking fails).

    python -m training.tighten_boxes --src data/processed/yolo/v5 --dst data/processed/yolo/v6 --vis 12
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def tighten(img: np.ndarray, box: tuple[float, float, float, float], thresh: int, pad: float,
            min_ink: int = 20) -> tuple[float, float, float, float]:
    """box = (cx, cy, w, h) normalized -> tightened box, same format."""
    H, W = img.shape[:2]
    cx, cy, bw, bh = box
    x0, x1 = max(0, int((cx - bw / 2) * W)), min(W, int(np.ceil((cx + bw / 2) * W)))
    y0, y1 = max(0, int((cy - bh / 2) * H)), min(H, int(np.ceil((cy + bh / 2) * H)))
    crop = img[y0:y1, x0:x1].astype(np.int16)
    if crop.shape[0] < 3 or crop.shape[1] < 3:
        return box
    border = np.concatenate([crop[0], crop[-1], crop[:, 0], crop[:, -1]])
    ink = np.abs(crop - np.median(border, axis=0)).max(axis=2) > thresh
    rows, cols = np.flatnonzero(ink.sum(1) >= 2), np.flatnonzero(ink.sum(0) >= 2)  # >= 2 px: ignore specks
    if ink.sum() < min_ink or not len(rows) or not len(cols):
        return box
    p = pad * W
    nx0, nx1 = max(x0, x0 + cols[0] - p), min(x1, x0 + cols[-1] + 1 + p)
    ny0, ny1 = max(y0, y0 + rows[0] - p), min(y1, y0 + rows[-1] + 1 + p)
    return ((nx0 + nx1) / 2 / W, (ny0 + ny1) / 2 / H, (nx1 - nx0) / W, (ny1 - ny0) / H)


def _selfcheck() -> None:
    img = np.full((1000, 800, 3), 255, np.uint8)
    img[100:120, 200:400] = 0  # a line of "text"
    out = tighten(img, (0.375, 0.11, 0.5, 0.06), thresh=60, pad=0.0)  # loose box x 100..500, y 80..140
    assert np.allclose(out, (300 / 800, 110 / 1000, 200 / 800, 20 / 1000), atol=1e-3), out
    assert tighten(np.full_like(img, 255), (0.5, 0.5, 0.2, 0.2), 60, 0.0) == (0.5, 0.5, 0.2, 0.2)  # no ink: kept


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--thresh", type=int, default=60, help="ink = channel difference to the background > thresh")
    ap.add_argument("--pad", type=float, default=0.003, help="padding as a fraction of page width")
    ap.add_argument("--vis", type=int, default=0, help="draw old (red) and new (green) boxes for N pages")
    args = ap.parse_args()
    _selfcheck()
    if args.dst.exists():
        raise SystemExit(f"{args.dst} đã tồn tại; chọn thư mục khác")

    stats = {"boxes": 0, "changed": 0, "area_ratio": [], "height_ratio": []}
    vis_left = args.vis
    for split in ("train", "val", "test"):
        (args.dst / "images" / split).mkdir(parents=True)
        (args.dst / "labels" / split).mkdir(parents=True)
        for img_path in sorted((args.src / "images" / split).glob("*.png")):
            dst_img = args.dst / "images" / split / img_path.name
            try:
                os.link(img_path, dst_img)
            except OSError:
                shutil.copy2(img_path, dst_img)
            lab = args.src / "labels" / split / f"{img_path.stem}.txt"
            if not lab.exists():
                continue
            img = np.asarray(Image.open(img_path).convert("RGB"))
            old, new = [], []
            for line in lab.read_text(encoding="utf-8").split("\n"):
                if not line.strip():
                    continue
                c, *b = line.split()
                b = tuple(map(float, b))
                t = tighten(img, b, args.thresh, args.pad)
                old.append((c, b))
                new.append((c, t))
                stats["boxes"] += 1
                stats["changed"] += t != b
                stats["area_ratio"].append(t[2] * t[3] / (b[2] * b[3]))
                stats["height_ratio"].append(t[3] / b[3])
            (args.dst / "labels" / split / lab.name).write_text(
                "".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, (x, y, w, h) in new), encoding="utf-8")
            if vis_left > 0 and split == "test":
                vis_left -= 1
                im = Image.fromarray(img)
                d = ImageDraw.Draw(im)
                H, W = img.shape[:2]
                for (_, (x, y, w, h)), color in [(o, "red") for o in old] + [(n, "lime") for n in new]:
                    d.rectangle([(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H], outline=color, width=3)
                (args.dst / "vis").mkdir(exist_ok=True)
                im.save(args.dst / "vis" / img_path.name)
    for f in ("data.yaml", "classes.txt", "split.json"):
        if (args.src / f).exists():
            text = (args.src / f).read_text(encoding="utf-8")
            (args.dst / f).write_text(text.replace(str(args.src.resolve()), str(args.dst.resolve())), encoding="utf-8")
    q = lambda xs: [round(float(np.percentile(xs, p)), 3) for p in (5, 25, 50, 75, 95)]  # noqa: E731
    report = {"src": str(args.src), "thresh": args.thresh, "pad": args.pad, "boxes": stats["boxes"],
              "changed": stats["changed"], "area_ratio_p5_25_50_75_95": q(stats["area_ratio"]),
              "height_ratio_p5_25_50_75_95": q(stats["height_ratio"])}
    (args.dst / "tighten_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
