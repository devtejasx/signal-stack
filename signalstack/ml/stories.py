"""Do two records report the same event, even in different words?

"Swiggy Instamart layoffs: company to fire 340 employees" and "Instamart to cut 340 jobs amid AI push" share few words but
are one story. Meaning alone is not enough (two unrelated share-price stories look alike), so a match also needs a small
time gap and shared names or numbers.
"""
from __future__ import annotations

import re
from datetime import datetime

import numpy as np
from rapidfuzz import fuzz

from .embed import embed
from .ground import names, numbers

MAX_DAYS_APART = 4
_CAP = re.compile(r"\b[A-Z][A-Za-z0-9&]*[A-Za-z0-9]\b")
_FUND_PAGE = re.compile(r"\b(direct|regular)[ -]*(plan|growth)|share price live|\bnav\b", re.I)
# News words that say what kind of story it is, not which story.
_PLAIN = set("""share shares stock stocks price prices target buy sell hold live updates update details here check know why what how who when
top best news today latest quick commerce market markets india indian report explained watch video says said ceo company companies firm
government court supreme high plea centre state new launch launches launched app apps user users data funding round ipo fund direct plan
growth equity nifty sensex bse nse week month year days people first big set rally gain gains fall falls jump jumps rise rises comment show
hn ask tell review reviews""".split())


def key(item: dict) -> dict:
    title = item.get("title") or ""
    caps = {w.lower() for w in _CAP.findall(title)} | names(title)
    return {"id": item.get("id"), "title": title, "text": f"{title}. {(item.get('snippet') or '')[:220]}",
            "names": {n for n in caps if n not in _PLAIN and len(n) > 1},
            "numbers": {n for n in numbers(title) if not (len(n) == 4 and n.startswith("20"))},
            "date": (item.get("published_at") or item.get("discovered_at") or "")[:10],
            "kind": item.get("source_type") or "", "publisher": item.get("publisher") or ""}


def days_apart(a: str, b: str) -> float:
    try:
        return abs((datetime.fromisoformat(a) - datetime.fromisoformat(b)).days)
    except ValueError:
        return 99


def is_same(a: dict, b: dict, meaning_title: float, meaning_text: float) -> bool:
    if days_apart(a["date"], b["date"]) > MAX_DAYS_APART:
        return False
    if a["title"].startswith(("★", "[", "Comment on:")) or b["title"].startswith(("★", "[", "Comment on:")):
        return False  # reviews, uploads and forum comments are separate opinions, never one story
    if a["numbers"] and b["numbers"] and not a["numbers"] & b["numbers"] and meaning_title < 0.9:
        return False  # "340 jobs" and "900 jobs" are two stories
    if _FUND_PAGE.search(a["title"]) or _FUND_PAGE.search(b["title"]):
        return False  # price pages of different funds have almost the same title
    shared = a["names"] & b["names"]
    same_number = any(len(n) > 1 for n in a["numbers"] & b["numbers"])
    union = len(a["names"] | b["names"]) or 1
    if same_number and shared and max(meaning_title, meaning_text) >= 0.62:
        return True
    if len(shared) >= 2 and len(shared) / union >= 0.4 and meaning_title >= 0.72 and meaning_text >= 0.8:
        return True
    return bool(shared) and meaning_title >= 0.84 and fuzz.token_set_ratio(a["title"], b["title"]) >= 55


class StoryIndex:
    """Recent records of one company, searched for an earlier report of the same event."""

    def __init__(self, items: list[dict]):
        self.keys = [key(i) for i in items]
        self.title_vecs = embed([k["title"] for k in self.keys]) if self.keys else np.zeros((0, 256), np.float32)
        self.text_vecs = embed([k["text"] for k in self.keys]) if self.keys else np.zeros((0, 256), np.float32)

    def find(self, item: dict) -> dict | None:
        if not self.keys:
            return None
        k = key(item)
        t, x = self.title_vecs @ embed([k["title"]])[0], self.text_vecs @ embed([k["text"]])[0]
        for n in np.argsort(-t)[:12]:
            if self.keys[n]["id"] != k["id"] and is_same(self.keys[n], k, float(t[n]), float(x[n])):
                return self.keys[n]
        return None

    def add(self, item: dict) -> None:
        k = key(item)
        self.keys.append(k)
        self.title_vecs = np.vstack([self.title_vecs, embed([k["title"]])])
        self.text_vecs = np.vstack([self.text_vecs, embed([k["text"]])])
