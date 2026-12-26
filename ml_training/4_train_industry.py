"""Step 4 - train and honestly test the industry model.

* Companies are split once (80 % train, 10 % tuning, 10 % test). A test company is never seen in training, neither its
  facts nor its homepage.
* The number that matters is the accuracy on real homepages of test companies, because that is what the app reads.
* Baselines: always guessing the most common industry, and matching the text with the industry descriptions.

    python ml_training/4_train_industry.py
"""
from __future__ import annotations

import gzip
import hashlib
import json
import time
from collections import Counter

import numpy as np
from labels import EXCLUDE, ROOT, classes, facts_text
from scipy import sparse
from sklearn.linear_model import LogisticRegression

from signalstack.ml import industry
from signalstack.ml.embed import MODELS, embed
from signalstack.ml.industries import INDUSTRIES, LABEL

DATA = ROOT / "data" / "ml"
ENGLISH = {"the", "and", "for", "with", "our", "your", "from", "are", "you", "that", "this", "about", "more", "all", "services"}


def split_of(cid: str) -> str:
    h = int(hashlib.sha1(cid.encode()).hexdigest(), 16) % 10
    return "test" if h == 0 else "tune" if h == 1 else "train"


def is_english(text: str) -> bool:
    w = industry.words(text)
    return len(w) >= 25 and sum(x in ENGLISH for x in w) / len(w) > 0.05


def page_text(p: dict) -> str:
    """The same text the app gives the model (see profile_builder.describe)."""
    return f"{p['title']}. {p['description']}. {'. '.join(p['headings'][:10])}. {p['text'][:1500]}"


def load():
    truth, rows = {}, []
    for line in gzip.open(DATA / "companies_raw.jsonl.gz", "rt", encoding="utf-8"):
        r = json.loads(line)
        if EXCLUDE.search(" ".join(r["industries"])):
            continue
        k = classes(r["industries"])
        if k:
            truth[r["id"]] = k
            rows.append((r["id"], "facts", facts_text(r), k[0], len(k)))
    for line in (DATA / "homepages.jsonl").open(encoding="utf-8"):
        p = json.loads(line)
        if "error" not in p and p["id"] in truth:
            t = page_text(p)
            if is_english(t):
                rows.append((p["id"], "homepage", t, truth[p["id"]][0], len(truth[p["id"]])))
    return rows, truth


def matrix(texts, vocab, idf):
    W_i, W_j = [], []
    for n, t in enumerate(texts):
        for w in set(industry.words(t)):
            if w in vocab:
                W_i.append(n)
                W_j.append(vocab[w])
    W = sparse.csr_matrix((idf[W_j], (W_i, W_j)), shape=(len(texts), len(vocab)), dtype=np.float32)
    norm = np.sqrt(W.multiply(W).sum(1)).A1 if hasattr(W.multiply(W).sum(1), "A1") else np.sqrt(np.asarray(W.multiply(W).sum(1))).ravel()
    W = sparse.diags(1 / np.maximum(norm, 1e-9)) @ W
    return sparse.hstack([sparse.csr_matrix(embed(texts)), W], format="csr")


def score(P, rows, truth, names):
    top = np.argsort(-P, 1)
    ok1 = [names[top[i, 0]] in truth[r[0]] for i, r in enumerate(rows)]
    ok3 = [any(names[j] in truth[r[0]] for j in top[i, :3]) for i, r in enumerate(rows)]
    return {"n": len(rows), "top1": round(float(np.mean(ok1)), 3), "top3": round(float(np.mean(ok3)), 3)}


def main():
    t0 = time.time()
    rows, truth = load()
    part = {s: [r for r in rows if split_of(r[0]) == s] for s in ("train", "tune", "test")}
    train = [r for r in part["train"] if r[4] <= 2]
    print({s: Counter(r[1] for r in v) for s, v in part.items()}, f"{time.time() - t0:.0f}s", flush=True)

    df = Counter(w for r in train for w in set(industry.words(r[2])))
    vocab = {w: i for i, w in enumerate(sorted(w for w, _ in Counter({w: n for w, n in df.items() if n >= 15}).most_common(5200)))}
    idf = np.array([np.log(len(train) / df[w]) for w in vocab], np.float32)
    names = list(INDUSTRIES)
    y = np.array([names.index(r[3]) for r in train])
    count = np.bincount(y, minlength=len(names))
    w = np.array([(4.0 if r[1] == "homepage" else 1.0) / np.sqrt(count[names.index(r[3])]) for r in train])
    w *= len(w) / w.sum()
    X = {s: matrix([r[2] for r in v], vocab, idf) for s, v in (("train", train), ("tune", part["tune"]), ("test", part["test"]))}
    best = None
    pages = [i for i, r in enumerate(part["tune"]) if r[1] == "homepage"]
    for C in (1.0, 4.0):
        m = LogisticRegression(C=C, max_iter=150, tol=1e-3).fit(X["train"], y, sample_weight=w)
        s = score(m.predict_proba(X["tune"][pages]), [part["tune"][i] for i in pages], truth, names)
        print(f"C={C}: tuning homepages {s}, {time.time() - t0:.0f}s", flush=True)
        if best is None or s["top1"] > best[0]:
            best = (s["top1"], C, m)
    m = best[2]

    # Calibrate: when the model says 70 %, it should be right about 70 % of the time.
    z = X["tune"][pages] @ m.coef_.T + m.intercept_
    yt = np.array([names.index(part["tune"][i][3]) for i in pages])

    def nll(T):
        q = z / T
        q = q - q.max(1, keepdims=True)
        return float(-(q[np.arange(len(yt)), yt] - np.log(np.exp(q).sum(1))).mean())
    T = min(np.arange(0.5, 4.01, 0.1), key=nll)

    scale = float(np.abs(m.coef_).max() / 32000)
    np.savez_compressed(MODELS / "industry_model.npz", coef=np.round(m.coef_ / scale).astype(np.int16), coef_scale=scale,
                        bias=m.intercept_.astype(np.float32), idf=idf)
    (MODELS / "industry_model.json").write_text(json.dumps({"classes": names, "words": list(vocab), "temperature": round(float(T), 2)}), encoding="utf-8")

    # Final test with the shipped code and files, on companies never used above.
    industry._m.clear()
    result = {"trained_on": dict(Counter(r[1] for r in train)), "C": best[1], "temperature": round(float(T), 2), "industries": len(names)}
    desc = embed([f"{LABEL[k]}. {', '.join(INDUSTRIES[k]['search'])}" for k in names])
    common = names[int(count.argmax())]
    for kind in ("homepage",):
        test = [r for r in part["test"] if r[1] == kind]
        pred = industry.predict([r[2] for r in test])
        P = np.array([[dict(p)[k] for k in names] for p in pred])
        res = score(P, test, truth, names)
        res["baseline_most_common"] = round(float(np.mean([common in truth[r[0]] for r in test])), 3)
        res["baseline_description_match"] = score(embed([r[2] for r in test]) @ desc.T, test, truth, names)["top1"]
        sure = P.max(1) >= 0.6
        right = np.array([names[i] in truth[r[0]] for i, r in zip(P.argmax(1), test)])
        res["when_sure"] = {"share": round(float(sure.mean()), 3), "right": round(float(right[sure].mean()), 3)}
        res["when_unsure"] = {"right": round(float(right[~sure].mean()), 3)}
        result[kind] = res
        if kind == "homepage":
            wrong = Counter((r[3], names[i]) for i, r, ok in zip(P.argmax(1), test, right) if not ok)
            result["common_mistakes"] = [f"{LABEL[a]} -> {LABEL[b]} ({n})" for (a, b), n in wrong.most_common(8)]
    (MODELS / "industry_scores.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
