"""Step 1 - collect open company data from DBpedia (CC BY-SA, extracted from Wikipedia).

For every company that has a website and an industry we keep: name, website, industries, country, short description, products,
services and categories. Finished fields are saved, so an interrupted run continues where it stopped.
Output: data/ml/companies_raw.jsonl.gz (git-ignored; only the trained files ship).

    python ml_training/1_fetch_companies.py
"""
from __future__ import annotations

import collections
import gzip
import json
import re
import string
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

DATA = Path(__file__).resolve().parent.parent / "data" / "ml"
OUT, FACTS = DATA / "companies_raw.jsonl.gz", DATA / "facts.json.gz"
UA = {"User-Agent": "SignalStackResearch/1.0 (open-source student project)"}
PAGE = 10_000
RES = "http://dbpedia.org/resource/"
BASE = '?c a dbo:Company ; foaf:homepage ?h ; dbo:industry ?i0 . FILTER(STRSTARTS(STR(?c),"%s%s"))'
EN = 'FILTER(!isLiteral(?v) || lang(?v)="" || langMatches(lang(?v),"en"))'
QUERIES = {
    "industry": "SELECT DISTINCT ?c ?v WHERE { " + BASE + " ?c dbo:industry ?v }",
    "home": "SELECT DISTINCT ?c ?v WHERE { " + BASE + " ?c foaf:homepage ?v }",
    "label": 'SELECT DISTINCT ?c ?v WHERE { ' + BASE + ' ?c rdfs:label ?v . FILTER(langMatches(lang(?v),"en")) }',
    "country": "SELECT DISTINCT ?c ?v WHERE { " + BASE + " { ?c dbo:locationCountry ?v } UNION { ?c dbp:hqLocationCountry ?v } }",
    "description": "SELECT DISTINCT ?c ?v WHERE { " + BASE + " ?c dbo:description ?v . " + EN + " }",
    "products": "SELECT DISTINCT ?c ?v WHERE { " + BASE + " { ?c dbo:product ?v } UNION { ?c dbo:service ?v } }",
    "category": "SELECT DISTINCT ?c ?v WHERE { " + BASE + " ?c <http://purl.org/dc/terms/subject> ?v }",
}


def run(job):
    kind, prefix = job
    rows, offset = [], 0
    while True:
        q = QUERIES[kind] % (RES, prefix) + f" LIMIT {PAGE} OFFSET {offset}"
        for attempt in range(4):
            try:
                r = httpx.get("https://dbpedia.org/sparql", headers=UA, timeout=60,
                              params={"query": q, "format": "application/sparql-results+json"})
                if r.status_code == 200:
                    b = r.json()["results"]["bindings"]
                    break
                if r.status_code in (401, 403):
                    raise SystemExit("DBpedia refuses automated requests; stopping.")
            except (httpx.HTTPError, ValueError):
                pass
            time.sleep(3 * (attempt + 1))
        else:
            print("  gave up on", kind, prefix, offset, flush=True)
            return kind, rows
        rows += [(x["c"]["value"].replace(RES, ""), x["v"]["value"].replace(RES, "").replace("Category:", "")) for x in b]
        if len(b) < PAGE:
            return kind, rows
        offset += PAGE


def clean(v: str) -> str:
    return re.sub(r"\s*\(.*?\)", "", v.replace("_", " ")).strip()


def main():
    t0 = time.time()
    DATA.mkdir(parents=True, exist_ok=True)
    data = json.loads(gzip.open(FACTS, "rt", encoding="utf-8").read()) if FACTS.exists() else {}
    todo = [k for k in QUERIES if k not in data]
    jobs = [(k, p) for k in todo for p in string.ascii_uppercase + string.digits]
    new = {k: collections.defaultdict(list) for k in todo}
    with ThreadPoolExecutor(5) as ex:
        for n, (kind, rows) in enumerate(ex.map(run, jobs), 1):
            for c, v in rows:
                new[kind][c].append(v)
            if n % 18 == 0:
                print(f"{n}/{len(jobs)} queries, {time.time() - t0:.0f}s", flush=True)
    data.update(new)
    if todo:
        with gzip.open(FACTS, "wt", encoding="utf-8") as f:
            f.write(json.dumps(data, ensure_ascii=False))
    with gzip.open(OUT, "wt", encoding="utf-8") as f:
        for c in sorted(data["home"]):
            def get(k, n=20):
                return list(dict.fromkeys(clean(x) for x in data[k].get(c, [])))[:n]
            f.write(json.dumps({"id": c, "name": (data["label"].get(c) or [c.replace("_", " ")])[0], "homes": data["home"][c][:3],
                                "industries": get("industry"), "country": get("country", 2),
                                "description": max(get("description") or [""], key=len), "products": get("products", 10),
                                "categories": get("category")}, ensure_ascii=False) + "\n")
    print(f"done: {len(data['home'])} companies, {time.time() - t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
