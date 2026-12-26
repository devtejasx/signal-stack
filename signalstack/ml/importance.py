"""How likely is it that a record matters to the founder? A small logistic model over facts the app has already worked out.

The first formula mostly counted shared words, so an app review with the word "shopping" ranked as high as a new law. Learned from marked records
(ml_training/8_train_importance.py): who it is about says most, then what happened, then how close the news is to our line of business. One
single app review is hardly ever important; reviews count together, in the report and under "What changed".
"""
from __future__ import annotations

import math

import numpy as np

from . import niches
from .embed import embed

WEIGHTS = {"review": -3.14, "own": 2.13, "competitor": 0.99, "market_niche": 0.67, "market_words": 0.29, "relevance": 1.79, "event": 1.85, "far": -0.78,
           "source": 0.61, "confirmed": 0.52}
START = -4.02
IMPORTANT = 0.3  # from this probability on a record is called important


def niche_of(p: dict) -> dict | None:
    """The niche of a profile; older profiles do not name one yet, so it is found from their own words."""
    if p.get("niche"):
        return niches.find(p["niche"])
    text = f"{p.get('summary') or ''} {', '.join(p.get('offerings', [])[:6])} {', '.join(p.get('category_keywords', [])[:6])}".strip(" ,")
    return niches.find(niches.nearest(text, 1)[0]) if text else None


def closeness(texts: list[str], titles: list[str], niche: dict | None) -> np.ndarray:
    """For every record: how close is it to our niche, and to the words people search it with? (0-1 each)"""
    if not niche or not texts:
        return np.zeros((len(texts), 2), np.float32)
    want = embed([f"{niche['label']}. {niche['about']}. {', '.join(niche['search'])}", *niche["search"]])
    a, b = embed(texts) @ want.T, embed(titles) @ want.T
    best = np.maximum(a, b)
    return np.stack([best[:, 0], best[:, 1:].max(1)], 1)


def features(r: dict) -> list[float]:
    """r: kind, review, niche, words, relevance, impact, near, credibility, corroborations"""
    market = r["kind"] in ("market", "internal")  # one row of an uploaded file is no headline either; the report groups them by theme
    return [float(r["review"]), float(r["kind"] == "own"), float(r["kind"] == "competitor"), r["niche"] * market, r["words"] * market, r["relevance"] or 0,
            r["impact"], float(r["near"] != "near"), r["credibility"] or 0, min(r["corroborations"] or 0, 3) / 3]


def probability(r: dict) -> float:
    return 1 / (1 + math.exp(-(START + sum(w * x for w, x in zip(WEIGHTS.values(), features(r))))))
