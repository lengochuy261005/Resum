"""Run every module's _selfcheck() in one go (no data, no model downloads).

    python -m scripts.selfcheck          # exit code 1 if any check fails
"""
from __future__ import annotations

import importlib
import sys
import time
import traceback

MODULES = [
    "cvparse.doc_reader", "cvparse.pdf_layout", "cvparse.regex_fields", "cvparse.structure",
    "ner.data", "ner.predict", "ner.weak_label",
    "match.jd", "match.metrics", "match.similar", "match.taxonomy",
    "rag.rag", "training.lm_lines", "training.tighten_boxes", "ner.wseg", "scripts.e2e_eval",
]


def main() -> int:
    failed = []
    for name in MODULES:
        t0 = time.time()
        try:
            importlib.import_module(name)._selfcheck()
            print(f"ok    {name} ({time.time() - t0:.1f}s)", flush=True)
        except Exception:  # report every failure, not just the first
            failed.append(name)
            print(f"FAIL  {name}\n{traceback.format_exc()}", flush=True)
    print(f"{len(MODULES) - len(failed)}/{len(MODULES)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
