"""Step 7 - train the model that names the event when no rule fits ("World Bank sees food prices staying high through 2027").

Three kinds of headlines, all kept on this computer in data/ml:
  headlines.jsonl         from step 6. The rules in ml/events.py label the ones they are sure about. The search phrase is only a weak hint.
  headlines_app.jsonl     the same, from companies that were scanned while building the app
  headlines_marked.jsonl  headlines that no rule could read, marked one by one (by an AI assistant)

To learn more than the phrases of the rules, the model also sees each headline with the deciding words taken out.
Test: five times, train without a fifth of the marked headlines and ask for exactly those - the job the model has in the app.
    python ml_training/7_train_events.py
"""
from __future__ import annotations

import json

import numpy as np
from labels import ROOT
from sklearn.linear_model import LogisticRegression

from signalstack.ml import events
from signalstack.ml.embed import MODELS, embed

SKIP = {"praise", "request", "webpage", "their_post", "discussion", "buying"}  # known from the source, never guessed from words
DATA = ROOT / "data" / "ml"
HINT, MARKED, SEED = 0.2, 3.0, 5  # how much a search hint and a marked headline count, next to 1 for a rule


def read(name: str) -> list[dict]:
    f = DATA / name
    return [json.loads(line) for line in f.open(encoding="utf-8")] if f.exists() else []


def by_rules() -> list[tuple[str, str, float]]:
    out = []
    for r in read("headlines.jsonl") + read("headlines_app.jsonl"):
        found = events.by_rule(r["title"])
        if found["event"] in SKIP:
            continue
        if found["event"] == "other" or found.get("vague"):
            if r["hint"]:
                out.append((r["title"], "other" if r["hint"] == "none" else r["hint"], 1.0 if r["hint"] == "none" else HINT))
            continue
        out.append((r["title"], found["event"], 1.0))
        rest = r["title"].replace(found["phrase"], " ")
        if len(rest.split()) >= 4:
            out.append((rest, found["event"], 1.0))
    return out


def fit(rows: list[tuple[str, str, float]]) -> LogisticRegression:
    texts, labels, weight = zip(*rows)
    return LogisticRegression(C=8, max_iter=600).fit(embed(list(texts)), labels, sample_weight=weight)


def main() -> None:
    rules, marked = by_rules(), [r for r in read("headlines_marked.jsonl")]
    fold = np.random.default_rng(SEED).integers(0, 5, len(marked))
    got = []
    for k in range(5):
        m = fit(rules + [(t, r["label"], MARKED) for r, f in zip(marked, fold) if f != k for t in (r["title"], events.first_sentence(r["text"])) if t])
        for r in (r for r, f in zip(marked, fold) if f == k):
            p = m.predict_proba(embed([t for t in (r["title"], events.first_sentence(r["text"])) if t])).mean(0)
            event, sure = events.choose({str(c): float(x) for c, x in zip(m.classes_, p)})
            got.append((r["label"], event, sure, r["title"]))
    exact = [g for g in got if g[1] != "other" and g[1] not in events.FAMILY]
    broad = [g for g in got if g[1] in events.FAMILY]
    ok = [g[0] == g[1] for g in exact] + [g[0] in events.FAMILY[g[1]] for g in broad]
    scores = {"headlines": len(read("headlines.jsonl")) + len(read("headlines_app.jsonl")), "marked": len(marked), "events": len({r[1] for r in rules}),
              "exact": len(exact), "exact_right": round(sum(ok[:len(exact)]) / max(1, len(exact)), 3),
              "topic_only": len(broad), "topic_right": round(sum(ok[len(exact):]) / max(1, len(broad)), 3)}
    print(json.dumps(scores, indent=1))
    for g, right in zip(exact + broad, ok):
        if not right:
            print(f"  {g[2]:.2f} said {g[1]}, marked {g[0]}: {g[3][:90]}")
    m = fit(rules + [(t, r["label"], MARKED) for r in marked for t in (r["title"], events.first_sentence(r["text"])) if t])
    np.savez_compressed(MODELS / "event_model.npz", W=m.coef_.astype(np.float32), b=m.intercept_.astype(np.float32), labels=np.array(m.classes_, dtype="U20"))
    (MODELS / "event_scores.json").write_text(json.dumps(scores), encoding="utf-8")


if __name__ == "__main__":
    main()
