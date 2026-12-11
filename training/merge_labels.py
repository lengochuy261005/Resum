"""Build the 11-class dataset from the original 13-class data/processed/yolo/v1 (config.LABEL_MERGE:
CERTIFICATION, LANGUAGE -> EDUCATION). The original stays untouched: images are hard-linked
(same drive, no extra space), labels are rewritten with the new ids, split.json is copied.

    python training/merge_labels.py            # -> data/processed/yolo/merged/
"""
from __future__ import annotations

import os
import shutil
import sys
from collections import Counter
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CLASS_NAMES, CLASS_TO_ID, DATASET_DIR, RAW_CLASS_NAMES, RAW_DATASET_DIR, merge_label  # noqa: E402

RAW_TO_NEW = {i: CLASS_TO_ID[merge_label(c)] for i, c in enumerate(RAW_CLASS_NAMES)}


def main() -> None:
    src, dst = RAW_DATASET_DIR, DATASET_DIR
    assert src.resolve() != dst.resolve()
    counts = {s: Counter() for s in ("train", "val", "test")}
    for split in counts:
        (dst / "images" / split).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / split).mkdir(parents=True, exist_ok=True)
        for img in (src / "images" / split).iterdir():
            out = dst / "images" / split / img.name
            if not out.exists():
                try:
                    os.link(img, out)
                except OSError:  # other drive / FS without hard links
                    shutil.copy2(img, out)
        for lab in (src / "labels" / split).glob("*.txt"):
            rows = []
            for row in lab.read_text(encoding="utf-8").splitlines():
                if row.strip():
                    c, *box = row.split()
                    new = RAW_TO_NEW[int(c)]
                    rows.append(" ".join([str(new), *box]))
                    counts[split][CLASS_NAMES[new]] += 1
            (dst / "labels" / split / lab.name).write_text("\n".join(rows) + "\n", encoding="utf-8")

    shutil.copy2(src / "split.json", dst / "split.json")
    (dst / "classes.txt").write_text("\n".join(CLASS_NAMES), encoding="utf-8")
    (dst / "data.yaml").write_text(yaml.safe_dump({
        "path": str(dst), "train": "images/train", "val": "images/val", "test": "images/test",
        "names": dict(enumerate(CLASS_NAMES))}, sort_keys=False, allow_unicode=True), encoding="utf-8")
    with open(dst / "stats.csv", "w", encoding="utf-8") as f:
        f.write("class_id,class,train,val,test,total\n")
        for i, c in enumerate(CLASS_NAMES):
            n = [counts[s][c] for s in counts]
            f.write(f"{i},{c},{','.join(map(str, n))},{sum(n)}\n")
    raw_cls = {split: Counter() for split in counts}  # sanity check: no box lost
    for split in counts:
        for lab in (src / "labels" / split).glob("*.txt"):
            raw_cls[split].update(r.split()[0] for r in lab.read_text(encoding="utf-8").splitlines() if r.strip())
        assert sum(raw_cls[split].values()) == sum(counts[split].values()), split
    print(f"-> {dst}  ({len(CLASS_NAMES)} classes)")
    print((dst / "stats.csv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
