"""Language-model line classifiers and YOLO box refinement for the layout experiments.

  phobert     PhoBERT-base (Nguyen & Nguyen, 2020) fine-tuned on one line + its context (last
              heading-like line, previous and next line). Text only: the language model decides
              the section of a line from what it says.
  layoutlmv3  LayoutLMv3-base (Huang et al., 2022) fine-tuned as a word tagger on text + box +
              page image; word probabilities are averaged per line. Baseline from document AI.
  refine_boxes  YOLO boxes corrected with the line probabilities of a language model: relabel each
              box by its lines, split a box where the line labels change, add boxes for lines that
              no box covers.

Both classifiers expose fit(docs) / proba(doc) / n_params() like line_classifier.LineClassifier.
"""
from __future__ import annotations

import math
import random
from collections import defaultdict

import numpy as np
import torch

from training.layout_lines import L2I, LABELS, ROOT, Doc, inside

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _train_loop(model, batches, epochs: int, lr: float, seed: int) -> None:
    """AdamW + linear warmup/decay, fp16 autocast on GPU. batches: list of dicts of tensors (CPU)."""
    _seed(seed)
    model.to(DEVICE).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total = epochs * len(batches)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / (0.1 * total)) * max(0.0, (total - s) / total))
    scaler = torch.amp.GradScaler(enabled=DEVICE == "cuda")
    for _ in range(epochs):
        for i in np.random.permutation(len(batches)):
            b = {k: v.to(DEVICE) for k, v in batches[i].items()}
            with torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
                loss = model(**b).loss
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
    model.eval()


# ----------------------------------------------------------------------------- PhoBERT
class PhoBERTLines:
    MODEL = "vinai/phobert-base"

    def __init__(self, seed: int = 42, epochs: int = 4, lr: float = 3e-5, batch: int = 16, max_len: int = 128,
                 model: str = MODEL):
        """model: the pre-trained PhoBERT, or a directory written by save() to reuse a fine-tuned one."""
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.seed, self.epochs, self.lr, self.batch, self.max_len = seed, epochs, lr, batch, max_len
        self.tok = AutoTokenizer.from_pretrained(model)
        _seed(seed)
        self.model = AutoModelForSequenceClassification.from_pretrained(model, num_labels=len(LABELS)).to(DEVICE).eval()

    def save(self, path) -> None:
        self.model.save_pretrained(path)
        self.tok.save_pretrained(path)

    @staticmethod
    def pairs(d: Doc) -> list[tuple[str, str]]:
        """(line, context) per line. ponytail: raw syllables, no VnCoreNLP word segmentation
        (PhoBERT was pre-trained on segmented text); add RDRSegmenter if the score matters."""
        out, head = [], ""
        for i, ln in enumerate(d.lines):
            if ln.dict_label and ln.looks_heading:
                head = ln.text
            prev = d.lines[i - 1].text if i else ""
            nxt = d.lines[i + 1].text if i + 1 < len(d.lines) else ""
            out.append((ln.text, f"{head} | {prev} | {nxt}"))
        return out

    def _enc(self, pairs):
        return self.tok([a for a, _ in pairs], [b for _, b in pairs], truncation=True,
                        max_length=self.max_len, padding=True, return_tensors="pt")

    def fit(self, docs: list[Doc]) -> PhoBERTLines:
        rows = [(p, L2I[ln.gt]) for d in docs for p, ln in zip(self.pairs(d), d.lines) if ln.gt is not None]
        random.Random(self.seed).shuffle(rows)
        batches = []
        for i in range(0, len(rows), self.batch):
            chunk = rows[i:i + self.batch]
            enc = self._enc([p for p, _ in chunk])
            batches.append({**enc, "labels": torch.tensor([y for _, y in chunk])})
        _train_loop(self.model, batches, self.epochs, self.lr, self.seed)
        return self

    @torch.no_grad()
    def proba(self, d: Doc) -> np.ndarray:
        pairs = self.pairs(d)
        out = []
        for i in range(0, len(pairs), 64):
            enc = {k: v.to(DEVICE) for k, v in self._enc(pairs[i:i + 64]).items()}
            with torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
                out.append(torch.softmax(self.model(**enc).logits.float(), -1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(LABELS)))

    def n_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())


# ----------------------------------------------------------------------------- LayoutLMv3
class LayoutLMv3Lines:
    MODEL = "microsoft/layoutlmv3-base"

    def __init__(self, seed: int = 42, epochs: int = 8, lr: float = 3e-5, batch: int = 1):
        from transformers import AutoModelForTokenClassification, LayoutLMv3Processor

        self.seed, self.epochs, self.lr, self.batch = seed, epochs, lr, batch
        self.proc = LayoutLMv3Processor.from_pretrained(self.MODEL, apply_ocr=False)
        _seed(seed)
        self.model = AutoModelForTokenClassification.from_pretrained(self.MODEL, num_labels=len(LABELS))

    @staticmethod
    def _pages(d: Doc):
        """Per page: (image, words, 0-1000 boxes, line index of each word)."""
        import pymupdf as fitz
        from PIL import Image

        out = []
        with fitz.open(ROOT / "data" / "raw" / "cv" / f"{d.cv}.pdf") as pdf:
            for page, (W, H) in sorted(d.page_size.items()):
                lines = [(i, ln) for i, ln in enumerate(d.lines) if ln.page == page]
                words, boxes, idx = [], [], []
                for w in d._words[page]:
                    cx, cy = (w[0] + w[2]) / 2, (w[1] + w[3]) / 2
                    hit = next((i for i, ln in lines if inside(cx, cy, ln.bbox, 1.0)), None)
                    if hit is None or not w[4].strip():
                        continue
                    words.append(w[4])
                    boxes.append([min(1000, max(0, int(1000 * v / s))) for v, s in zip(w[:4], (W, H, W, H))])
                    idx.append(hit)
                if words:
                    pix = pdf[page].get_pixmap(dpi=72)
                    out.append((Image.frombytes("RGB", (pix.width, pix.height), pix.samples), words, boxes, idx))
        return out

    def _enc(self, img, words, boxes, labels=None):
        return self.proc(img, words, boxes=boxes, word_labels=labels, truncation=True, max_length=512,
                         stride=128, return_overflowing_tokens=True, return_offsets_mapping=True,
                         padding="max_length", return_tensors="pt")

    def fit(self, docs: list[Doc]) -> LayoutLMv3Lines:
        items = []
        for d in docs:
            for img, words, boxes, idx in self._pages(d):
                y = [L2I[d.lines[i].gt] if d.lines[i].gt is not None else -100 for i in idx]
                enc = self._enc(img, words, boxes, y)
                for k in range(len(enc["input_ids"])):
                    pv = enc["pixel_values"][k]
                    items.append({"input_ids": enc["input_ids"][k], "attention_mask": enc["attention_mask"][k],
                                  "bbox": enc["bbox"][k], "pixel_values": torch.as_tensor(np.asarray(pv)),
                                  "labels": enc["labels"][k]})
        random.Random(self.seed).shuffle(items)
        batches = [{k: torch.stack([it[k] for it in items[i:i + self.batch]]) for k in items[0]}
                   for i in range(0, len(items), self.batch)]
        _train_loop(self.model, batches, self.epochs, self.lr, self.seed)
        return self

    @torch.no_grad()
    def proba(self, d: Doc) -> np.ndarray:
        acc = np.zeros((len(d.lines), len(LABELS)))
        cnt = np.zeros(len(d.lines))
        for img, words, boxes, idx in self._pages(d):
            enc = self._enc(img, words, boxes)
            for k in range(len(enc["input_ids"])):
                b = {"input_ids": enc["input_ids"][k:k + 1], "attention_mask": enc["attention_mask"][k:k + 1],
                     "bbox": enc["bbox"][k:k + 1],
                     "pixel_values": torch.as_tensor(np.asarray(enc["pixel_values"][k]))[None]}
                b = {key: v.to(DEVICE) for key, v in b.items()}
                with torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
                    p = torch.softmax(self.model(**b).logits[0].float(), -1).cpu().numpy()
                for t, w in enumerate(enc.word_ids(k)):
                    if w is not None:
                        acc[idx[w]] += p[t]
                        cnt[idx[w]] += 1
        acc[cnt == 0] = 1.0  # lines without words: uniform
        return acc / acc.sum(1, keepdims=True)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())


# ----------------------------------------------------------------------------- YOLO + LM
def refine_boxes(d: Doc, page: int, boxes: list, P: np.ndarray, min_run: int = 2) -> list:
    """YOLO boxes [(area, label, (x0, y0, x1, y1))] of one page (PDF points) + LM line probabilities
    P (n_lines, n_labels) -> refined boxes, same format:
      1. each line goes to the smallest box holding its centre;
      2. a box takes the label with the highest summed probability over its lines;
      3. inside a box, runs of >= min_run lines with another LM label become their own horizontal band;
      4. runs of lines outside every box become new boxes (union of their lines)."""
    lines = [i for i, ln in enumerate(d.lines) if ln.page == page]
    owner = {}
    for i in lines:
        b = d.lines[i].bbox
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        owner[i] = next((k for k, (_, _, bb) in enumerate(boxes) if inside(cx, cy, bb)), None)
    members = defaultdict(list)
    for i in lines:
        members[owner[i]].append(i)

    out = []
    for k, (_, lab, bb) in enumerate(boxes):
        ids = sorted(members.get(k, []), key=lambda i: d.lines[i].bbox[1])
        if not ids:
            out.append((lab, bb))  # no text (photo, icon...): keep as is
            continue
        runs = []  # [label, [line ids]] by reading order, short runs merged into the previous one
        for i in ids:
            li = LABELS[int(P[i].argmax())]
            if runs and runs[-1][0] == li:
                runs[-1][1].append(i)
            else:
                runs.append([li, [i]])
        merged = []
        for r in runs:
            if merged and len(r[1]) < min_run:
                merged[-1][1] += r[1]
            else:
                merged.append(r)
        if len(merged) == 1:
            out.append((LABELS[int(P[ids].sum(0).argmax())], bb))
            continue
        y0 = bb[1]
        for j, (_, rid) in enumerate(merged):
            y1 = bb[3] if j == len(merged) - 1 else (d.lines[rid[-1]].bbox[3] + d.lines[merged[j + 1][1][0]].bbox[1]) / 2
            out.append((LABELS[int(P[rid].sum(0).argmax())], (bb[0], y0, bb[2], y1)))
            y0 = y1
    # lines no YOLO box covers
    free = members.get(None, [])
    run: list[int] = []
    for i in free + [None]:
        li = None if i is None else LABELS[int(P[i].argmax())]
        if run and (i is None or li != LABELS[int(P[run[-1]].argmax())] or i != run[-1] + 1):
            bs = [d.lines[j].bbox for j in run]
            out.append((LABELS[int(P[run].sum(0).argmax())],
                        (min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs))))
            run = []
        if i is not None:
            run.append(i)
    return sorted(((b[2] - b[0]) * (b[3] - b[1]), lab, b) for lab, b in out)


def box_f1(pred: dict, gt: dict, thr: float = 0.5) -> dict:
    """Micro P/R/F1 of boxes at IoU >= thr, same class, greedy matching per page.
    pred / gt: {(cv, page): [(area, label, bbox)]}."""
    def iou(a, b):
        ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        inter = ix * iy
        u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / u if u > 0 else 0.0

    tp = n_pred = n_gt = 0
    for key in gt:
        g, p = gt[key], pred.get(key, [])
        n_gt += len(g)
        n_pred += len(p)
        used = set()
        for _, lab, pb in p:
            best = max(((iou(pb, gb), j) for j, (_, gl, gb) in enumerate(g) if gl == lab and j not in used),
                       default=(0.0, None))
            if best[0] >= thr:
                used.add(best[1])
                tp += 1
    P, R = tp / max(n_pred, 1), tp / max(n_gt, 1)
    return {"p": P, "r": R, "f1": 2 * P * R / max(P + R, 1e-9), "n_pred": n_pred, "n_gt": n_gt}


def _selfcheck() -> None:  # refine_boxes / box_f1 on a toy page
    from training.layout_lines import Line

    def ln(y, text):
        return Line(text, (10, y, 200, y + 10), 10, False, 0, 0, "X", False, None, False, False)

    d = Doc("toy", [ln(10, "Học vấn"), ln(25, "Đại học A"), ln(40, "Kỹ năng"), ln(55, "Python"), ln(80, "Sở thích")],
            {0: (300, 300)}, 10, {0})
    one = lambda lab: np.eye(len(LABELS))[L2I[lab]]
    P = np.stack([one("EDUCATION"), one("EDUCATION"), one("SKILLS"), one("SKILLS"), one("OTHER")])
    yolo = [(190 * 60, "EDUCATION", (5, 5, 205, 68))]  # one box over two sections, last line uncovered
    ref = refine_boxes(d, 0, yolo, P)
    assert sorted(lab for _, lab, _ in ref) == ["EDUCATION", "OTHER", "SKILLS"], ref
    gt = {("toy", 0): [(0, "EDUCATION", (5, 5, 205, 36)), (0, "SKILLS", (5, 36, 205, 68)),
                       (0, "OTHER", (10, 80, 200, 90))]}
    assert box_f1({("toy", 0): ref}, gt)["f1"] == 1.0
    assert box_f1({("toy", 0): yolo}, gt)["f1"] < 1.0
    print("refine_boxes / box_f1: OK")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="self-check, or fine-tune PhoBERT on the train split and save it")
    ap.add_argument("--fit-save", type=str, default=None, help="directory for the fine-tuned PhoBERT line classifier")
    a = ap.parse_args()
    if a.fit_save:
        from training.layout_lines import load_split
        PhoBERTLines().fit(load_split("train")).save(a.fit_save)
        print("->", a.fit_save)
    else:
        _selfcheck()
