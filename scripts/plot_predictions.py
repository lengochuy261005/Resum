"""Draw section boxes on CV pages: hand labels vs the 3 pipelines, side by side.

    python scripts/plot_predictions.py --phobert models/line_classifier/2026-10-31 [--cvs CV_7 CV_22]

Panels: (a) hand labels (data/processed/yolo/v3), (b) P1 rules on the PDF text layer, (c) P2 YOLO,
(d) P3 YOLO boxes refined by the PhoBERT line classifier (training/lm_lines.refine_boxes).
Default CVs: the first 6 test CVs. -> outputs/figures/predictions/<cv>_page<k>.png
"""
import argparse
import sys
from itertools import groupby
from pathlib import Path

import pymupdf as fitz
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import DATASET_DIR, merge_label  # noqa: E402
from cvparse.pdf_layout import SectionParser  # noqa: E402
from cvparse.visualize import _font, color_for  # noqa: E402
from training.layout_lines import _gt_boxes, build_doc, split_cvs  # noqa: E402
from training.lm_lines import PhoBERTLines, refine_boxes  # noqa: E402

DPI = 100


def draw(img: Image.Image, boxes, scale: float, title: str) -> Image.Image:
    im = img.copy()
    d = ImageDraw.Draw(im, "RGBA")
    font = _font(max(12, im.width // 55))
    for _, lab, (x0, y0, x1, y1) in boxes:
        col = color_for(lab)
        b = [x0 * scale, y0 * scale, x1 * scale, y1 * scale]
        d.rectangle(b, outline=col + (255,), width=3, fill=col + (30,))
        tb = d.textbbox((0, 0), lab, font=font)
        d.rectangle([b[0], b[1], b[0] + tb[2] + 6, b[1] + tb[3] + 4], fill=col + (230,))
        d.text((b[0] + 3, b[1] + 1), lab, fill=(255, 255, 255), font=font)
    head = Image.new("RGB", (im.width, 40), "white")
    ImageDraw.Draw(head).text((10, 8), title, fill=(0, 0, 0), font=_font(22))
    out = Image.new("RGB", (im.width, im.height + 40), "white")
    out.paste(head, (0, 0))
    out.paste(im, (0, 40))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, default=ROOT / "models/v3/yolo11s_coco.pt")
    ap.add_argument("--phobert", type=Path, required=True)
    ap.add_argument("--cvs", nargs="*", default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/figures/predictions")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO
    yolo = YOLO(str(args.weights))
    lm = PhoBERTLines(model=str(args.phobert))
    parser = SectionParser()
    for cv in args.cvs or split_cvs("test")[:6]:
        pdf = ROOT / "data" / "raw" / "cv" / f"{cv}.pdf"
        doc = build_doc(parser, cv, None)
        if doc is None or not doc.lines:
            print(f"  ! {cv}: no text layer, skipped")
            continue
        P = lm.proba(doc)
        tagged = parser.label_lines(pdf)
        with fitz.open(pdf) as f:
            for page in sorted(doc.page_size):
                W, H = doc.page_size[page]
                pix = f[page].get_pixmap(dpi=DPI)
                img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                scale = DPI / 72
                lab_file = next((DATASET_DIR / "labels" / s / f"{cv}_page_{page + 1:03d}.txt"
                                 for s in ("train", "val", "test")
                                 if (DATASET_DIR / "labels" / s / f"{cv}_page_{page + 1:03d}.txt").exists()), None)
                gt = _gt_boxes(lab_file, W, H) if lab_file else []
                # P1: consecutive rule lines with one label -> one box (as cvparse.pipeline._rule_regions)
                rules = []
                for lab, grp in groupby((t for t in tagged if t.line.page == page), key=lambda t: t.label):
                    bs = [t.line.bbox for t in grp]
                    rules.append((0, lab, (min(b[0] for b in bs), min(b[1] for b in bs),
                                           max(b[2] for b in bs), max(b[3] for b in bs))))
                r = yolo.predict(img, imgsz=1024, conf=0.25, verbose=False)[0]
                k = W / pix.width
                raw = sorted(((x1 - x0) * (y1 - y0) * k * k, merge_label(yolo.names[int(c)]),
                              (x0 * k, y0 * k, x1 * k, y1 * k))
                             for (x0, y0, x1, y1), c in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist()))
                refined = refine_boxes(doc, page, raw, P)
                panels = [draw(img, gt, scale, "(a) Nhãn tay"), draw(img, rules, scale, "(b) P1: luật"),
                          draw(img, raw, scale, "(c) P2: YOLO11s"), draw(img, refined, scale, "(d) P3: YOLO + PhoBERT")]
                out = Image.new("RGB", (sum(p.width for p in panels) + 30, panels[0].height), "white")
                x = 0
                for p in panels:
                    out.paste(p, (x, 0))
                    x += p.width + 10
                out.save(args.out / f"{cv}_page{page + 1}.png")
        print(f"  {cv}: {len(doc.page_size)} page(s)")
    print("->", args.out)


if __name__ == "__main__":
    main()
