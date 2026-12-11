"""Label Studio NER export -> word-level BIO examples -> model inputs.

Expected export (JSON, one task per CV section, as written by `cvparse.pdf_layout --ls-tasks`):
    [{"data": {"cv": "CV_1", "section": "EDUCATION", "text": "..."},
      "annotations": [{"result": [{"value": {"start": 0, "end": 12, "labels": ["SCHOOL"]}}]}]}]
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset

from config import merge_label

TOKEN_RE = re.compile(r"\w+|[^\w\s]")


@dataclass
class Example:
    cv: str
    section: str
    words: list[str]
    tags: list[str]
    # word segmentation (ner/wseg.py): model input units ("Kế_toán") and how many words each covers;
    # labels and metrics stay on `words`
    units: list[str] | None = None
    groups: list[int] | None = None
    breaks: list[int] | None = None  # indices of words that start a new line (segmentation stays inside a line)


def line_breaks(text: str, matches: list) -> list[int]:
    """Indices of the TOKEN_RE matches preceded by a line break in `text`."""
    return [i for i in range(1, len(matches)) if "\n" in text[matches[i - 1].end():matches[i].start()]]


def expand(unit_tags: list[str], groups: list[int]) -> list[str]:
    """Unit-level tags -> word-level tags: the other words of a unit continue its entity (I-)."""
    out = []
    for t, n in zip(unit_tags, groups, strict=False):
        out += [t] + ["O" if t == "O" else f"I-{t[2:]}"] * (n - 1)
    return out


def bio_tags(text: str, spans: list[tuple[int, int, str]]) -> tuple[list[str], list[str]]:
    """Split on words/punctuation; a word inside a span gets B-/I- of that span."""
    words, tags, prev_span = [], [], None
    for m in TOKEN_RE.finditer(text):
        span = next((sp for sp in spans if sp[0] <= m.start() < sp[1]), None)
        tag = "O" if span is None else f"{'I' if span == prev_span else 'B'}-{span[2]}"
        words.append(m.group())
        tags.append(tag)
        prev_span = span
    return words, tags


def task_examples(task: dict) -> list[Example]:
    """One Example per section. A CV-level task carries its sections either as `section`
    regions in the annotation (corrected in the UI) or in data["sections"]; an old
    section-level task is a single section named by data["section"]."""
    anns = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
    if not anns:
        return []  # unlabeled task
    data, results = task["data"], anns[-1]["result"]
    cv, text = str(data.get("cv", task.get("id"))), data["text"]
    regions = [((r["value"]["start"], r["value"]["end"], r["value"]["labels"][0]), r.get("from_name", "label"))
               for r in results if r.get("type", "labels") == "labels" and "labels" in r.get("value", {})]
    ner = [sp for sp, name in regions if name == "label"]
    secs = ([sp for sp, name in regions if name == "section"]
            or data.get("sections") or [(0, len(text), data.get("section", "OTHER"))])
    examples = []
    for s, e, lab in sorted(secs):
        # the section prefix must match inference, where CERTIFICATION/LANGUAGE/PROJECT/REFERENCE
        # are already merged (config.LABEL_MERGE, the 9 YOLO / rules classes)
        lab = merge_label(lab)
        # NER spans crossing a section boundary are dropped
        words, tags = bio_tags(text[s:e], [(a - s, b - s, t) for a, b, t in ner if s <= a and b <= e])
        if words:
            examples.append(Example(cv, lab, words, tags,
                                    breaks=line_breaks(text[s:e], list(TOKEN_RE.finditer(text[s:e])))))
    return examples


def load_ls_export(path: Path) -> list[Example]:
    tasks = json.loads(Path(path).read_text(encoding="utf-8"))
    return [ex for task in tasks for ex in task_examples(task)]


def split_by_cv(examples: list[Example], seed: int, dev: float = 0.1, test: float = 0.1):
    """All sections of one CV land in the same split (no leakage between train and test)."""
    cvs = sorted({e.cv for e in examples})
    random.Random(seed).shuffle(cvs)
    n_test, n_dev = round(len(cvs) * test), round(len(cvs) * dev)
    test_cv, dev_cv = set(cvs[:n_test]), set(cvs[n_test:n_test + n_dev])
    pick = lambda keep: [e for e in examples if keep(e.cv)]  # noqa: E731
    return (pick(lambda c: c not in test_cv and c not in dev_cv),
            pick(lambda c: c in dev_cv), pick(lambda c: c in test_cv))


def label_list(examples: list[Example]) -> list[str]:
    types = sorted({t[2:] for e in examples for t in e.tags if t != "O"})
    return ["O"] + [f"{p}-{t}" for t in types for p in "BI"]


class NerDataset(Dataset):
    """Each item is one chunk of <= max_len subwords. CRF runs on first subwords only.

    With use_section=True every chunk starts with the section name ("EDUCATION :"), a cheap
    stand-in for the section-title context that helped in Wei et al. 2020 (tagged O).
    """

    def __init__(self, examples: list[Example], tokenizer, label2id: dict[str, int],
                 max_len: int = 256, use_section: bool = True) -> None:
        self.items: list[dict] = []
        budget = max_len - 2  # [CLS] ... [SEP]
        for ex in examples:
            prefix = [ex.section, ":"] if use_section else []
            words, groups = (ex.units, ex.groups) if ex.groups else (ex.words, [1] * len(ex.words))
            first = [0]  # index in ex.words of each unit's first word
            for n in groups[:-1]:
                first.append(first[-1] + n)
            tags = [ex.tags[i] for i in first]  # a unit takes the tag of its first word
            pieces = [tokenizer.tokenize(w) or [tokenizer.unk_token] for w in words]
            pre_pieces = [tokenizer.tokenize(w) for w in prefix]
            start = 0
            while start < len(words):
                used, end = sum(map(len, pre_pieces)), start
                while end < len(words) and used + len(pieces[end]) <= budget:
                    used += len(pieces[end])
                    end += 1
                end = max(end, start + 1)  # a single over-long word still makes progress
                item = self._encode(tokenizer, pre_pieces + pieces[start:end],
                                    ["O"] * len(prefix) + tags[start:end], label2id, max_len)
                if ex.groups:  # for scoring on words: unit predictions are expanded with `groups`
                    g = ([1] * len(prefix) + groups[start:end])[:len(item["word_index"])]
                    w0 = first[start]
                    item["groups"] = g
                    item["word_tags"] = (["O"] * len(prefix) + ex.tags[w0:w0 + sum(groups[start:end])])[:sum(g)]
                self.items.append(item)
                start = end

    @staticmethod
    def _encode(tokenizer, word_pieces, tags, label2id, max_len) -> dict:
        ids, word_index = [tokenizer.cls_token_id], []
        for wp in word_pieces:
            word_index.append(len(ids))
            ids += tokenizer.convert_tokens_to_ids(wp)
        ids = ids[: max_len - 1] + [tokenizer.sep_token_id]
        word_index = [i for i in word_index if i < max_len - 1]
        return {"input_ids": ids, "word_index": word_index,
                "tags": [label2id.get(t, 0) for t in tags[: len(word_index)]]}

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        return self.items[idx]


def make_collate(pad_id: int):
    def collate(batch: list[dict]) -> dict[str, torch.Tensor]:
        t_len = max(len(b["input_ids"]) for b in batch)
        w_len = max(len(b["word_index"]) for b in batch)
        out = {k: torch.zeros(len(batch), n, dtype=torch.long)
               for k, n in (("input_ids", t_len), ("attention_mask", t_len),
                            ("word_index", w_len), ("tags", w_len))}
        out["input_ids"].fill_(pad_id)
        out["word_mask"] = torch.zeros(len(batch), w_len, dtype=torch.bool)
        for i, b in enumerate(batch):
            n, w = len(b["input_ids"]), len(b["word_index"])
            out["input_ids"][i, :n] = torch.tensor(b["input_ids"])
            out["attention_mask"][i, :n] = 1
            out["word_index"][i, :w] = torch.tensor(b["word_index"])
            out["tags"][i, :w] = torch.tensor(b["tags"])
            out["word_mask"][i, :w] = True
        return out
    return collate


def _selfcheck() -> None:
    text = "Đại học Bách Khoa\n\nPython, SQL"
    sec = lambda s, e, lab: {"from_name": "section", "type": "labels",  # noqa: E731
                             "value": {"start": s, "end": e, "labels": [lab]}}
    ent = lambda s, e, lab: {"from_name": "label", "type": "labels",  # noqa: E731
                             "value": {"start": s, "end": e, "labels": [lab]}}
    task = {"data": {"cv": "CV_X", "text": text},
            "annotations": [{"result": [sec(0, 17, "EDUCATION"), sec(19, 30, "SKILLS"),
                                        ent(0, 17, "SCHOOL"), ent(19, 25, "SKILL"),
                                        ent(10, 22, "ORG")]}]}  # crosses sections -> dropped
    ex = task_examples(task)
    assert [e.section for e in ex] == ["EDUCATION", "SKILLS"], ex
    assert ex[0].tags == ["B-SCHOOL", "I-SCHOOL", "I-SCHOOL", "I-SCHOOL"], ex[0]
    assert ex[1].words == ["Python", ",", "SQL"] and ex[1].tags == ["B-SKILL", "O", "O"], ex[1]
    # no section regions in the annotation -> data["sections"]; old per-section task still works
    task["annotations"][0]["result"] = [ent(19, 25, "SKILL")]
    task["data"]["sections"] = [[0, 17, "EDUCATION"], [19, 30, "SKILLS"]]
    assert [e.tags for e in task_examples(task)] == [["O"] * 4, ["B-SKILL", "O", "O"]]
    old = {"data": {"cv": "CV_Y", "section": "SKILLS", "text": "SQL"},
           "annotations": [{"result": [{"value": {"start": 0, "end": 3, "labels": ["SKILL"]}}]}]}
    assert task_examples(old)[0].section == "SKILLS" and task_examples(old)[0].tags == ["B-SKILL"]
    old["data"]["section"] = "CERTIFICATION"  # training prefix = the merged label seen at inference
    assert task_examples(old)[0].section == "EDUCATION"
    print("ner.data selfcheck OK")


if __name__ == "__main__":
    _selfcheck()
