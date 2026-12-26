"""Learns what this founder finds useful from the Useful / Not useful buttons.

A small logistic regression is trained per company on the clicks. Records nobody has judged yet join the training as weak
examples of the opposite, so one click already helps. Its influence grows with the number of clicks (never above 50 %), which
keeps a few early clicks from hiding important news.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from .. import db
from .embed import embed

MAX_WEIGHT = 0.5
_CATS = ("customers", "competitors", "market", "internal")
_TOPICS = ("regulation", "pricing", "acquisition", "product_launch", "funding", "partnership", "expansion", "people", "complaint",
           "demand_data", "technology", "other")


def influence(clicks: int) -> float:
    return min(MAX_WEIGHT, clicks / (clicks + 12))


def _features(items: list[dict], texts: list[str]) -> np.ndarray:
    E = embed(texts)
    extra = np.zeros((len(items), len(_CATS) + len(_TOPICS) + 1), np.float32)
    for n, it in enumerate(items):
        if it.get("category") in _CATS:
            extra[n, _CATS.index(it["category"])] = 0.4
        if it.get("topic") in _TOPICS:
            extra[n, len(_CATS) + _TOPICS.index(it["topic"])] = 0.5
        extra[n, -1] = 0.4 if it.get("competitor_id") else 0.0
    return np.hstack([E, extra])


def votes(company_id: int) -> dict[int, int]:
    return {r["item_id"]: r["value"] for r in db.q("SELECT item_id, value FROM feedback WHERE company_id=? ORDER BY id", (company_id,))}


def predict(company_id: int, items: list[dict], texts: list[str]) -> dict[int, tuple[float, float, str]]:
    """item id -> (how useful it probably is 0-1, influence on the score, plain-English reason). Empty without clicks."""
    v = {i: s for i, s in votes(company_id).items() if s}
    pos = {it["id"]: n for n, it in enumerate(items)}
    judged = [(pos[i], s) for i, s in v.items() if i in pos]
    if not judged:
        return {}
    X = _features(items, texts)
    idx = [n for n, _ in judged]
    y = [1 if s > 0 else 0 for _, s in judged]
    w = [1.0] * len(idx)
    rest = [n for n in range(len(items)) if n not in set(idx)]
    if rest:
        rng = np.random.default_rng(0)
        fill = rng.choice(rest, size=min(len(rest), 40), replace=False)
        want = [c for c in (0, 1) if y.count(c) < 3]  # classes with few clicks borrow weak examples
        for c in want:
            idx += [int(n) for n in fill]
            y += [c] * len(fill)
            w += [0.6 / len(fill)] * len(fill)
    if len(set(y)) < 2:
        return {}
    model = LogisticRegression(C=4.0, class_weight="balanced", max_iter=500).fit(X[idx], y, sample_weight=w)
    p = model.predict_proba(X)[:, 1]
    weight = influence(len(judged))
    out = {}
    for n, it in enumerate(items):
        s = v.get(it["id"], 0)
        why = ("you marked this as useful" if s > 0 else "you marked this as not useful" if s < 0 else
               "similar to what you marked useful" if p[n] >= 0.65 else "similar to what you marked not useful" if p[n] <= 0.35 else "")
        out[it["id"]] = (float(p[n]), max(weight, 0.4) if s else weight, why)
    return out
