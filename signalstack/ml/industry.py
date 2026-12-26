"""Which industry is this company in? A logistic regression on sentence vectors plus word features.

Trained on company introductions and real homepages (ml_training/4_train_industry.py; scores in docs/ML_MODEL.md).
"""
from __future__ import annotations

import json
import threading

import numpy as np

from .embed import MODELS, embed
from .industries import LABEL

_lock = threading.Lock()
_m: dict = {}


def _load() -> dict:
    with _lock:
        if not _m:
            z = np.load(MODELS / "industry_model.npz")
            meta = json.loads((MODELS / "industry_model.json").read_text(encoding="utf-8"))
            _m.update(coef=z["coef"].astype(np.float32) * float(z["coef_scale"]), bias=z["bias"], idf=z["idf"],
                      vocab={w: i for i, w in enumerate(meta["words"])}, classes=meta["classes"], temperature=meta["temperature"])
    return _m


def words(text: str) -> list[str]:
    import re
    return re.findall(r"[a-z]{3,}", (text or "").lower())


def features(texts: list[str], vocab: dict[str, int], idf: np.ndarray, mask_names: list[str] | None = None) -> np.ndarray:
    """Sentence vector + weighted word presence, both unit length."""
    W = np.zeros((len(texts), len(vocab)), np.float32)
    for n, t in enumerate(texts):
        for w in set(words(t)):
            if w in vocab:
                W[n, vocab[w]] = 1.0
    W *= idf
    W /= np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-9)
    return np.hstack([embed(texts), W])


def predict(texts: list[str]) -> list[list[tuple[str, float]]]:
    """For every text: industries with their probability, most likely first."""
    m = _load()
    z = (features(texts, m["vocab"], m["idf"]) @ m["coef"].T + m["bias"]) / m["temperature"]
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return [[(m["classes"][i], float(row[i])) for i in np.argsort(-row)] for row in p]


def label(key: str) -> str:
    return LABEL.get(key, key)
