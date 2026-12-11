"""Predict NER spans for a CV-level Label Studio task with a checkpoint from ner.train.

    python -m ner.predict            # selfcheck (tiny random encoder, no download)

Used by labelstudio/ml_backend/model.py. The checkpoint is reloaded when its file changes,
so a finished auto-retrain is picked up on the next request.
"""
from __future__ import annotations

import threading
from pathlib import Path

import torch

from .data import TOKEN_RE, Example, NerDataset, expand, line_breaks, make_collate
from .metrics import spans as bio_spans
from .model import TransformerCRF


class NerPredictor:
    def __init__(self, ckpt_path: Path, device: str | None = None) -> None:
        from transformers import AutoTokenizer
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        cfg = ckpt["config"]
        self.labels: list[str] = cfg["labels"]
        self.max_len = int(cfg.get("max_len", 256))
        self.use_section = not cfg.get("no_section", False)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tok = AutoTokenizer.from_pretrained(cfg["model"])
        # encoder weights come from the checkpoint: skip loading the pretrained ones first
        self.model = TransformerCRF(cfg["model"], len(self.labels), use_crf=not cfg.get("no_crf", False),
                                    pretrained=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device).eval()
        self.collate = make_collate(self.tok.pad_token_id)
        self.seg = None
        if cfg.get("wseg"):
            from .wseg import Segmenter
            self.seg = Segmenter()

    def predict(self, text: str, sections: list, batch_size: int = 16) -> list[tuple[int, int, str]]:
        """-> [(char_start, char_end, type)] over the whole CV text. All chunks of all sections
        go through the model together (batches of `batch_size`), not one pass per section."""
        secs, items, n_chunks = [], [], []
        for s, e, sec in sections:
            words = list(TOKEN_RE.finditer(text[s:e]))
            if not words:
                continue
            ex = Example("", sec, [w.group() for w in words], ["O"] * len(words))
            if self.seg:
                ex.units, ex.groups = self.seg.group(ex.words, line_breaks(text[s:e], words))
            ds = NerDataset([ex], self.tok, {"O": 0}, self.max_len, self.use_section)
            secs.append((s, words))
            items += ds.items
            n_chunks.append(len(ds.items))
        rows: list[list[int]] = []
        for i in range(0, len(items), batch_size):
            batch = {k: v.to(self.device) for k, v in self.collate(items[i:i + batch_size]).items()}
            rows += self.model.decode(batch)
        n_prefix = 2 if self.use_section else 0
        out, k = [], 0
        for (s, words), n in zip(secs, n_chunks, strict=True):
            # chunks are consecutive slices of the section's words, each led by the prefix
            tags = []
            for row, item in zip(rows[k:k + n], items[k:k + n], strict=True):
                row = [self.labels[t] for t in row]
                tags += (expand(row, item["groups"]) if "groups" in item else row)[n_prefix:]
            k += n
            tags += ["O"] * (len(words) - len(tags))  # over-long chunk truncated by _encode
            for a, b, typ in sorted(bio_spans(tags[:len(words)])):
                out.append((s + words[a].start(), s + words[b - 1].end(), typ))
        return out


class _Cache:
    def __init__(self) -> None:
        self._lock, self._key, self._pred = threading.Lock(), None, None

    def get(self, path: Path, device: str | None = None) -> NerPredictor:
        key = (str(path), Path(path).stat().st_mtime)
        with self._lock:
            if self._key != key:
                self._pred, self._key = NerPredictor(Path(path), device), key
            return self._pred


CACHE = _Cache()


def _selfcheck() -> None:
    import tempfile

    from transformers import BertConfig, BertModel, BertTokenizerFast

    with tempfile.TemporaryDirectory() as d:
        vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", ":", ",", "skills", "python", "sql", "đại", "học"]
        Path(d, "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
        BertTokenizerFast(str(Path(d, "vocab.txt"))).save_pretrained(d)
        BertModel(BertConfig(vocab_size=len(vocab), hidden_size=8, num_hidden_layers=1,
                             num_attention_heads=1, intermediate_size=8)).save_pretrained(d)
        labels = ["O", "B-SKILL", "I-SKILL"]
        m = TransformerCRF(d, len(labels))
        with torch.no_grad():  # force the CRF to always say B-SKILL
            m.crf.transitions.fill_(0)
            m.crf.start_transitions.fill_(0)
            m.emission.weight.zero_()
            m.emission.bias.copy_(torch.tensor([0.0, 10.0, 0.0]))
        ckpt = Path(d, "ner.pt")
        torch.save({"model_state_dict": m.state_dict(),
                    "config": {"model": d, "labels": labels, "max_len": 8}}, ckpt)
        text = "Đại học\n\nPython, SQL, Python, SQL"
        got = CACHE.get(ckpt).predict(text, [(0, 7, "EDUCATION"), (9, len(text), "SKILLS")])
        # max_len 8 forces several chunks; every word must come back exactly once, at the right offsets
        assert [text[a:b] for a, b, _ in got] == ["Đại", "học", "Python", ",", "SQL", ",", "Python", ",", "SQL"], got
        assert {t for *_, t in got} == {"SKILL"}
    print("ner.predict selfcheck OK")


if __name__ == "__main__":
    _selfcheck()
