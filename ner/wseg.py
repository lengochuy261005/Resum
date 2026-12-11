"""Vietnamese word segmentation (VnCoreNLP RDRSegmenter) aligned to the NER syllable tokens.

PhoBERT was pre-trained on word-segmented text ("Kế_toán tổng_hợp"), so with --wseg the model reads segmented
words while labels and metrics stay on the syllable tokens of ner.data.TOKEN_RE (scores stay comparable).

    seg = Segmenter()
    seg.group(["Kế", "toán", "tổng", "hợp", ",", "TP", ".", "HCM"])
    # -> (["Kế_toán", "tổng_hợp", ",", "TP.HCM"], [2, 2, 1, 3])

Needs Java and the VnCoreNLP jar + wordsegmenter model in models/pretrained/vncorenlp (see docs/huong_dan_chay.md).
"""
from __future__ import annotations

import glob
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VNCORENLP_DIR = ROOT / "models" / "pretrained" / "vncorenlp"


def align(words: list[str], segmented: list[str]) -> tuple[list[str], list[int]]:
    """Map segmenter tokens onto `words`: each segmented token covers the next words whose concatenation
    equals it (underscores removed). On any mismatch the rest falls back to one word per unit."""
    units, groups, i = [], [], 0
    for tok in segmented:
        target, acc, j = tok.replace("_", ""), "", i
        while j < len(words) and len(acc) < len(target):
            acc += words[j]
            j += 1
        if acc != target or j == i:
            break
        units.append(tok)
        groups.append(j - i)
        i = j
    units += words[i:]
    groups += [1] * (len(words) - i)
    return units, groups


class Segmenter:
    def __init__(self, model_dir: Path = VNCORENLP_DIR) -> None:
        if not os.environ.get("JAVA_HOME"):  # pyjnius needs it; take the newest installed JRE/JDK
            homes = sorted(glob.glob(r"C:\Program Files\Java\j*"))
            if homes:
                os.environ["JAVA_HOME"] = homes[-1]
        import py_vncorenlp
        cwd = os.getcwd()  # VnCoreNLP chdirs into its model folder
        try:
            self.model = py_vncorenlp.VnCoreNLP(annotators=["wseg"], save_dir=str(model_dir))
        finally:
            os.chdir(cwd)

    def group(self, words: list[str], breaks: list[int] | None = None) -> tuple[list[str], list[int]]:
        """breaks: word indices that start a new line; each line is segmented on its own, otherwise
        capitalised words of two lines merge ("So_Chic_Studio_Đà" from "So Chic Studio" + "Đà Nẵng")."""
        units, groups = [], []
        edges = [0, *(breaks or []), len(words)]
        for a, b in zip(edges, edges[1:]):
            if b > a:
                u, g = align(words[a:b], " ".join(self.model.word_segment(" ".join(words[a:b]))).split())
                units += u
                groups += g
        return units, groups


def _selfcheck() -> None:
    w = ["Kế", "toán", "tổng", "hợp", ",", "TP", ".", "HCM"]
    assert align(w, ["Kế_toán", "tổng_hợp", ",", "TP.HCM"]) == (["Kế_toán", "tổng_hợp", ",", "TP.HCM"], [2, 2, 1, 3])
    assert align(w, ["Kế_toán", "XX", "hợp"]) == (["Kế_toán", "tổng", "hợp", ",", "TP", ".", "HCM"], [2, 1, 1, 1, 1, 1, 1])
    assert align([], []) == ([], [])


if __name__ == "__main__":
    _selfcheck()
    print("wseg align ok")
