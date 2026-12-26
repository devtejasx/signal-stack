"""Sentence vectors from word-piece vectors (numpy only).

The vectors were distilled from all-MiniLM-L6-v2 (see ml_training/2_distill_word_vectors.py). A text is split into word
pieces, and the vectors are averaged with frequent words counting less, so "visa cap" outweighs "the" and "of".
"""
from __future__ import annotations

import re
import threading
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np

MODELS = Path(__file__).parent / "models"
MAX_PIECES = 256
_SPLIT = re.compile(r"[a-z0-9]+|[^\sa-z0-9]")
_lock = threading.Lock()
_state: dict = {}


def _load() -> dict:
    with _lock:
        if not _state:
            z = np.load(MODELS / "word_vectors.npz")
            _state["V"] = z["vectors"].astype(np.float32) * z["scale"]
            words = (MODELS / "vocab.txt").read_text(encoding="utf-8").split("\n")
            _state["vocab"] = {w: i for i, w in enumerate(words)}
            f = MODELS / "word_weights.npy"
            _state["w"] = np.load(f).astype(np.float32) if f.exists() else np.ones(len(words), np.float32)
    return _state


@lru_cache(maxsize=50_000)
def _pieces(word: str) -> tuple[int, ...]:
    """Greedy longest-match word pieces, the same scheme BERT uses."""
    vocab = _load()["vocab"]
    if word in vocab:
        return (vocab[word],)
    out, start = [], 0
    while start < len(word):
        end = len(word)
        while end > start:
            piece = word[start:end] if start == 0 else "##" + word[start:end]
            if piece in vocab:
                out.append(vocab[piece])
                break
            end -= 1
        else:
            return ()
        start = end
    return tuple(out)


def token_ids(text: str) -> list[int]:
    text = unicodedata.normalize("NFD", (text or "").lower())
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    ids: list[int] = []
    for w in _SPLIT.findall(text):
        if len(w) > 1 or w.isalnum():
            ids += _pieces(w)
            if len(ids) >= MAX_PIECES:
                break
    return ids[:MAX_PIECES]


def embed(texts: list[str]) -> np.ndarray:
    """One unit-length vector per text (all zeros for an empty text)."""
    s = _load()
    out = np.zeros((len(texts), s["V"].shape[1]), np.float32)
    for n, t in enumerate(texts):
        ids = token_ids(t)
        if ids:
            w = s["w"][ids]
            out[n] = (s["V"][ids] * w[:, None]).sum(0) / max(float(w.sum()), 1e-6)
    norm = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.maximum(norm, 1e-9)


def similarity(a: list[str], b: list[str]) -> np.ndarray:
    """Cosine similarity of every text in a with every text in b."""
    return embed(a) @ embed(b).T
