"""Repair broken Vietnamese syllables ("Ch ứ ng ch ỉ") in pre-split NER task files.

The tasks were built when cvparse/doc_reader.py joined every PDF span with a space; PDFs that draw
accented letters with a separate Type3 font came out as "Công ty c ổ ph ầ n". This script re-reads
each CV's PDF, pairs the old line text (spans joined by " ") with the new one (join_spans), and
deletes the extra spaces in the task text. Every NER / section span is moved to the new offsets.
The input files are not touched.

    python scripts/fix_broken_syllables.py --src data/processed/ner/v1 --dst data/processed/ner/v2 --cv-dir data/raw/cv
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cvparse.doc_reader import join_spans  # noqa: E402
from cvparse.postprocess import clean_line  # noqa: E402

SPLITS = ("train", "test", "test_real")


def line_fixes(pdf: Path) -> dict[str, str]:
    """old line text -> repaired line text, for the lines of `pdf` whose text changes."""
    fixes = {}
    with pymupdf.open(str(pdf)) as doc:
        for page in doc:
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    spans = [s for s in line["spans"] if s["text"].strip()]
                    if len(spans) < 2:
                        continue
                    old, new = clean_line(" ".join(s["text"] for s in spans)), clean_line(join_spans(spans))
                    if old != new and is_space_deletion(old, new):
                        fixes[old] = new
    return fixes


def is_space_deletion(old: str, new: str) -> bool:
    """True when `new` is `old` with some spaces removed (nothing else changed)."""
    i = 0
    for ch in old:
        if i < len(new) and ch == new[i]:
            i += 1
        elif ch != " ":
            return False
    return i == len(new)


def repair(text: str, fixes: dict[str, str]) -> tuple[str, list[int]]:
    """-> (new text, keep) where keep[i] says whether old char i survives. Longest fragments first."""
    drop = [False] * len(text)
    for old in sorted(fixes, key=len, reverse=True):
        new, start = fixes[old], text.find(old)
        while start != -1:
            if not any(drop[start:start + len(old)]):
                j = 0
                for k, ch in enumerate(old):
                    if j < len(new) and ch == new[j]:
                        j += 1
                    else:  # an extra space
                        drop[start + k] = True
            start = text.find(old, start + len(old))
    new_text = "".join(ch for ch, d in zip(text, drop, strict=True) if not d)
    return new_text, [not d for d in drop]


def offset_map(keep: list[int]) -> list[int]:
    """old offset (0..len) -> new offset."""
    out, n = [], 0
    for k in keep:
        out.append(n)
        n += k
    out.append(n)
    return out


def fix_task(task: dict, fixes: dict[str, str]) -> int:
    """Repair one task in place; returns the number of deleted characters."""
    text = task["data"]["text"]
    new_text, keep = repair(text, fixes)
    if new_text == text:
        return 0
    m = offset_map(keep)
    task["data"]["text"] = new_text
    for ann in task.get("annotations", []):
        for r in ann.get("result", []):
            v = r.get("value", {})
            if "start" in v and "end" in v:
                v["start"], v["end"] = m[v["start"]], m[v["end"]]
                # a span that started on a deleted space must not start/end with whitespace
                while v["start"] < v["end"] and new_text[v["start"]].isspace():
                    v["start"] += 1
                while v["end"] > v["start"] and new_text[v["end"] - 1].isspace():
                    v["end"] -= 1
                if "text" in v:
                    v["text"] = new_text[v["start"]:v["end"]]
    if "sections" in task["data"]:
        task["data"]["sections"] = [[m[s], m[e], lab] for s, e, lab in task["data"]["sections"]]
    return len(text) - len(new_text)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=Path("data/processed/ner/v1"))
    ap.add_argument("--dst", type=Path, default=Path("data/processed/ner/v2"))
    ap.add_argument("--cv-dir", type=Path, default=Path("data/raw/cv"))
    args = ap.parse_args()
    if args.dst.exists():
        sys.exit(f"{args.dst} exists; choose a new folder")
    args.dst.mkdir(parents=True)

    report = {"src": str(args.src), "cvs": {}}
    fixed_text: dict[str, dict] = {}
    for split in SPLITS:
        tasks = json.loads((args.src / f"{split}.json").read_text(encoding="utf-8"))
        for task in tasks:
            cv = task["data"]["cv"]
            pdf = args.cv_dir / f"{cv}.pdf"
            if not pdf.exists():
                continue
            fixes = line_fixes(pdf)
            if fixes and (n := fix_task(task, fixes)):
                report["cvs"][cv] = {"split": split, "deleted_chars": n, "fixed_lines": len(fixes)}
                fixed_text[cv] = task
        (args.dst / f"{split}.json").write_text(json.dumps(tasks, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{split}: {sum(v['split'] == split for v in report['cvs'].values())} CVs repaired")

    # all.json = train + test + test_real with the same repairs
    if (args.src / "all.json").exists():
        tasks = json.loads((args.src / "all.json").read_text(encoding="utf-8"))
        tasks = [fixed_text.get(t["data"]["cv"], t) for t in tasks]
        (args.dst / "all.json").write_text(json.dumps(tasks, ensure_ascii=False, indent=1), encoding="utf-8")
    for name in ("build_dataset.py", "build_dataset.yaml", "report.json"):
        if (args.src / name).exists():
            shutil.copy2(args.src / name, args.dst / name)
    (args.dst / "fix_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"total {len(report['cvs'])} CVs repaired -> {args.dst}")


if __name__ == "__main__":
    main()
