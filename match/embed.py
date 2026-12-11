"""Sentence embeddings shared by match/ and rag/: multilingual E5 through plain transformers.

E5 expects "query: " for the question / JD side and "passage: " for the CV side; vectors are
mean-pooled over the attention mask and L2-normalised, so a dot product is the cosine similarity.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

DEFAULT_MODEL = "intfloat/multilingual-e5-small"


class Embedder:
    def __init__(self, model_name: str = DEFAULT_MODEL, device: str | None = None, max_length: int = 512) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.name, self.max_length = model_name, max_length
        # EMBED_DEVICE=cpu keeps the (small) encoder off a GPU that is busy training
        self.device = device or os.getenv("EMBED_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()

    def encode(self, texts: list[str], kind: str = "passage", batch_size: int = 32) -> np.ndarray:
        """kind: "query" or "passage" (E5 prefixes). Returns float32 [n, dim], unit length."""
        out = []
        for i in range(0, len(texts), batch_size):
            batch = [f"{kind}: {t}" for t in texts[i:i + batch_size]]
            enc = self.tok(batch, padding=True, truncation=True, max_length=self.max_length,
                           return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                h = self.model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
            e = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            out.append(self.torch.nn.functional.normalize(e, dim=-1).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.model.config.hidden_size), np.float32)


def cached_encode(emb: Embedder, keys: list[str], texts: list[str], cache: Path, kind: str = "passage") -> np.ndarray:
    """Encode `texts`, reusing vectors stored in `cache` (.npz) when key, text and model are unchanged."""
    sig = [hashlib.sha1(f"{emb.name}|{kind}|{t}".encode("utf-8")).hexdigest() for t in texts]
    old = {}
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        old = {(k, s): v for k, s, v in zip(z["keys"], z["sig"], z["vecs"])}
    todo = [i for i, (k, s) in enumerate(zip(keys, sig)) if (k, s) not in old]
    if todo:
        new = emb.encode([texts[i] for i in todo], kind)
        for i, v in zip(todo, new):
            old[(keys[i], sig[i])] = v
    vecs = np.stack([old[(k, s)] for k, s in zip(keys, sig)]) if keys else np.zeros((0, 1), np.float32)
    if todo:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, keys=np.array(keys), sig=np.array(sig), vecs=vecs)
    return vecs
