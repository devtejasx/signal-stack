"""Step 8 - learn how much each fact says about the importance of a record (the numbers in ml/importance.py).

evals/importance_marks.json holds 381 records of 20 companies, marked important or not by an AI assistant that did not see the app's answer.
Test: every company is left out once, the model learns from the other 19 and orders the records of the one it has not seen.
    python ml_training/8_train_importance.py
"""
from __future__ import annotations

import json

import numpy as np
from labels import ROOT
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from signalstack.ml import importance

rows = json.loads((ROOT / "evals" / "importance_marks.json").read_text(encoding="utf-8"))["records"]
X = np.array([importance.features(r) for r in rows], float)
y = np.array([r["important"] for r in rows])
company = np.array([r["company"] for r in rows])


def model() -> LogisticRegression:
    return LogisticRegression(C=1, max_iter=2000)


p = np.zeros(len(y))
for c in set(company):
    p[company == c] = model().fit(X[company != c], y[company != c]).predict_proba(X[company == c])[:, 1]
top = [y[i[np.argsort(-p[i])][:5]].mean() for c in sorted(set(company)) if len(i := np.where(company == c)[0])]
said = p >= importance.IMPORTANT
print(f"order (AUC) {roc_auc_score(y, p):.3f} | best 5 per company right {np.mean(top):.0%} | called important {said.sum()}, right {y[said].mean():.0%}, "
      f"found {y[said].sum() / y.sum():.0%}")
m = model().fit(X, y)
print("WEIGHTS =", {n: round(float(w), 2) for n, w in zip(importance.WEIGHTS, m.coef_[0])}, "\nSTART =", round(float(m.intercept_[0]), 2))
