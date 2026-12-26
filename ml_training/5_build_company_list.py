"""Step 5 - build the list of companies that ships with the app (offline look-up and look-alikes).

    python ml_training/5_build_company_list.py
"""
from __future__ import annotations

import gzip
import json
import re
from collections import Counter

import numpy as np
from labels import EXCLUDE, ROOT, classes, facts_text

from signalstack.ml.embed import MODELS, embed
from signalstack.ml.industries import LABEL
from signalstack.textutil import domain_of

DATA = ROOT / "data" / "ml"
GONE = re.compile(r"\b(defunct|disestablished|disestablishments|former companies|ceased|bankrupt|dissolved|out of business)\b", re.I)
SHARED = ("facebook.com", "twitter.com", "google.com", "linkedin.com", "wordpress.com", "blogspot.com", "archive.org", "wikipedia.org",
          "youtube.com", "instagram.com", "webcitation.org", "myspace.com", "yahoo.com", "geocities.com")
COUNTRY = {"United States of America": "USA", "United States": "USA", "U.S.": "USA", "US": "USA", "United Kingdom": "UK", "England": "UK",
           "Scotland": "UK", "People's Republic of China": "China", "Republic of Ireland": "Ireland", "United Arab Emirates": "UAE"}
NATION = {"Indian": "India", "American": "USA", "British": "UK", "Canadian": "Canada", "Australian": "Australia", "German": "Germany",
          "French": "France", "Japanese": "Japan", "Chinese": "China", "Italian": "Italy", "Spanish": "Spain", "Dutch": "Netherlands",
          "Swedish": "Sweden", "Swiss": "Switzerland", "Singaporean": "Singapore", "Irish": "Ireland", "Israeli": "Israel",
          "Brazilian": "Brazil", "South Korean": "South Korea", "Danish": "Denmark", "Norwegian": "Norway", "Finnish": "Finland",
          "Indonesian": "Indonesia", "Pakistani": "Pakistan", "Bangladeshi": "Bangladesh", "Malaysian": "Malaysia", "Mexican": "Mexico"}


def about(r: dict, country: str, industry: str) -> str:
    """One readable line about the company, made only from its recorded facts."""
    d = r["description"].strip().rstrip(".")
    if len(d) >= 12:
        text = d[0].upper() + d[1:]
    else:
        kinds = [i for i in r["industries"] if len(i) < 40][:2]
        text = f"Company in {' and '.join(kinds).lower() or industry.lower()}" + (f", based in {country}" if country else "")
    if r["products"]:
        text += f". Offers {', '.join(r['products'][:5])}"
    return text[:300] + "."


def main():
    rows, seen = [], set()
    for line in gzip.open(DATA / "companies_raw.jsonl.gz", "rt", encoding="utf-8"):
        r = json.loads(line)
        k = classes(r["industries"])
        if not k or EXCLUDE.search(" ".join(r["industries"])) or \
                GONE.search(" ".join(r["categories"]) + " " + r["description"]):
            continue
        dom = next((d for d in map(domain_of, r["homes"]) if d and "." in d and not d.endswith(SHARED)), "").split(":")[0]
        if not dom or dom in seen:
            continue
        seen.add(dom)
        head = r["description"] + " " + " ".join(r["categories"])
        country = next((COUNTRY.get(c, c) for c in r["country"] if len(c) < 25), "") or \
            next((c for w, c in NATION.items() if re.search(rf"\b{w}\b", head)), "")
        name = re.sub(r"\s*\([^)]*\)", "", re.sub(r"\s+\d$", "", r["name"])).replace(" ,", ",").strip(" ,")
        half = name[:len(name) // 2].strip()
        if half and name == f"{half} {half}":  # some labels hold the name twice
            name = half
        rows.append({"name": name, "domain": dom, "industry": k[0],
                     "country": country, "about": about(r, country, LABEL[k[0]]),
                     "_text": f"{facts_text(r)} {LABEL[k[0]]}"})
    V = embed([r.pop("_text") for r in rows])
    np.save(MODELS / "company_vectors.npy", np.round(V / np.abs(V).max(1, keepdims=True) * 127).astype(np.int8))
    with gzip.open(MODELS / "companies.jsonl.gz", "wt", encoding="utf-8", compresslevel=9) as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(len(rows), "active companies;", Counter(r["country"] for r in rows).most_common(12))
    print({p.name: f"{p.stat().st_size / 1e6:.1f} MB" for p in MODELS.iterdir()})


if __name__ == "__main__":
    main()
