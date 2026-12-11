"""YOLO labels (data/processed/yolo/v1, 13 raw classes) -> Label Studio tasks with the boxes as annotations,
so already-labelled CVs can be reviewed / corrected in a fresh Label Studio project.

python labelstudio/yolo_to_tasks.py      -> labelstudio/tasks/tasks_from_yolo_<time>.json (Project > Import)

One task per CV (multi-page config), pages = every PNG of that CV in PNG_DIR, in page order.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import (BASE_DIR, LS_DIR, PNG_DIR, RAW_CLASS_NAMES, RAW_DATASET_DIR,  # noqa: E402
                    cv_group, natural_key)
from labelstudio.core import local_files_url, parse_label_config, to_ls_results  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, default=RAW_DATASET_DIR / "labels")
    ap.add_argument("--pages-dir", type=Path, default=PNG_DIR)
    ap.add_argument("--doc-root", type=Path, default=BASE_DIR)
    ap.add_argument("--label-config", type=Path, default=LS_DIR / "label_config.xml")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    cfg = parse_label_config(args.label_config.read_text(encoding="utf-8"))
    assert cfg.multipage, "expects the multi-page config (python labelstudio/make_config.py)"
    labels = {f.stem: f for f in args.labels.rglob("*.txt")}
    pages: dict[str, list[Path]] = {}
    for img in sorted(args.pages_dir.rglob("*_page_*.png"), key=natural_key):
        pages.setdefault(cv_group(img.stem), []).append(img)

    tasks, n_box = [], 0
    for cv in sorted({cv_group(s) for s in labels}, key=natural_key):
        imgs = pages.get(cv)
        if not imgs:
            print(f"  ! {cv}: no PNG in {args.pages_dir}, skipped")
            continue
        result = []
        for k, img in enumerate(imgs):
            lab = labels.get(img.stem)
            if lab is None:
                continue
            with Image.open(img) as im:
                W, H = im.size
            dets = []
            for row in lab.read_text(encoding="utf-8").splitlines():
                if row.strip():
                    c, x, y, w, h = row.split()
                    x, y, w, h = float(x) * W, float(y) * H, float(w) * W, float(h) * H
                    dets.append((RAW_CLASS_NAMES[int(c)], x - w / 2, y - h / 2, x + w / 2, y + h / 2, 1.0))
            r, _ = to_ls_results(dets, W, H, cfg, item_index=k)
            for box in r:
                box.pop("score")
            result += r
        n_box += len(result)
        tasks.append({"data": {cfg.value_key: [local_files_url(p, args.doc_root) for p in imgs],
                               "cv_name": imgs[0].stem.split("_page_")[0]},
                      "annotations": [{"result": result}]})

    out = Path(args.out or LS_DIR / "tasks" / f"tasks_from_yolo_{datetime.now():%Y%m%d_%H%M}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(tasks, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(tasks)} CV, {n_box} box -> {out}  (Project > Import)")


if __name__ == "__main__":
    main()
