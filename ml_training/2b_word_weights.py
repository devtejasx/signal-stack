"""Step 2b - make common words count less in sentence vectors ("what", "the", "company" carry little meaning).

weight = a / (a + how often the word piece occurs), measured on the homepages and company facts we collected.
    python ml_training/2b_word_weights.py
"""
from __future__ import annotations

import gzip
import json
import sqlite3
from collections import Counter

import numpy as np
from labels import ROOT

from signalstack.ml.embed import MODELS, _load, token_ids

A = 1e-3


def main():
    c: Counter = Counter()
    for line in (ROOT / "data" / "ml" / "homepages.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        if "error" not in r:
            for part in (r["title"] + ". " + r["description"], *[r["text"][i:i + 700] for i in range(0, 2100, 700)]):
                c.update(token_ids(part))
    con = sqlite3.connect(f"file:{(ROOT / 'deploy' / 'seed.db').as_posix()}?mode=ro", uri=True)
    for t, s in con.execute("SELECT title, snippet FROM items"):
        c.update(token_ids(f"{t}. {s or ''}"))
    # Question words hardly occur on websites, so they are added by hand as very common.
    total = sum(c.values())
    for w in "what who when where why how which did do does was is are the of recently tell me please happening".split():
        for i in token_ids(w):
            c[i] = max(c[i], int(total * 0.01))
    p = np.zeros(len(_load()["vocab"]))
    for i, n in c.items():
        p[i] = n / total
    w = (A / (A + p)).astype(np.float32)
    np.save(MODELS / "word_weights.npy", np.round(w, 4).astype(np.float16))
    print(f"{total} word pieces counted; the: {w[token_ids('the')[0]]:.2f}, visa: {w[token_ids('visa')[0]]:.2f}")


if __name__ == "__main__":
    main()
