"""Built-in list of real companies (from Wikipedia/DBpedia, CC BY-SA), so the app knows something without the internet.

find()       - look a company up by website or name
look_alikes() - companies that do the same thing, which are the first guesses for competitors
"""
from __future__ import annotations

import gzip
import json
import re
import threading

import numpy as np

from .embed import MODELS, embed

_lock = threading.Lock()
_kb: dict = {}
_LEGAL = re.compile(r"\b(inc|ltd|limited|pvt|private|llc|plc|corp|corporation|company|co|gmbh|ag|sa|holdings?|group)\b\.?", re.I)


def norm(name: str) -> str:
    base = re.sub(r"\(.*?\)", " ", name or "")
    short = re.sub(r"[^a-z0-9]", "", _LEGAL.sub(" ", base).lower())
    return short or re.sub(r"[^a-z0-9]", "", base.lower())


def _load() -> dict:
    with _lock:
        if not _kb:
            f = MODELS / "companies.jsonl.gz"
            rows = [json.loads(x) for x in gzip.open(f, "rt", encoding="utf-8")] if f.exists() else []
            _kb["rows"] = rows
            _kb["domain"] = {}
            _kb["name"] = {}
            for i, r in enumerate(rows):
                if r["domain"]:
                    _kb["domain"].setdefault(r["domain"], i)
                _kb["name"].setdefault(norm(r["name"]), []).append(i)
            v = MODELS / "company_vectors.npy"
            _kb["V"] = np.load(v).astype(np.float32) if v.exists() else np.zeros((0, 256), np.float32)
            _kb["V"] /= np.maximum(np.linalg.norm(_kb["V"], axis=1, keepdims=True), 1e-9)
    return _kb


def size() -> int:
    return len(_load()["rows"])


def find(name: str = "", domain: str = "") -> dict | None:
    kb = _load()
    if domain and domain in kb["domain"]:
        return kb["rows"][kb["domain"][domain]]
    hits = kb["name"].get(norm(name), []) if name else []
    if domain and hits:  # same name but another website: only trust it when the website name matches too
        stem = domain.split(".")[0]
        hits = [i for i in hits if (kb["rows"][i]["domain"] or "").split(".")[0] == stem]
    return kb["rows"][hits[0]] if hits else None


def look_alikes(text: str, industries: list[tuple[str, float]], countries: list[str], n: int = 12, skip: set[str] = frozenset()) -> list[dict]:
    """Similar companies: same kind of business first, companies from the same country preferred."""
    kb = _load()
    if not kb["rows"] or not text:
        return []
    s = kb["V"] @ embed([text])[0]
    want = {k: p for k, p in industries[:3]}
    home = countries[0] if countries else ""
    bonus = np.array([(0.10 * want.get(r["industry"], -0.6)) + (0.12 if home and r["country"] == home else 0) for r in kb["rows"]], np.float32)
    out = []
    for i in np.argsort(-(s + bonus)):
        r = kb["rows"][i]
        if s[i] < 0.42 or len(out) >= n:
            break
        if r["domain"] and r["domain"] not in skip and norm(r["name"]) not in skip and not any(len(x) > 4 and norm(r["name"]).startswith(x) for x in skip):
            out.append({**r, "similarity": round(float(s[i]), 3)})
    return out
