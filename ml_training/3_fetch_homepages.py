"""Step 3 - read the homepage of a balanced sample of companies, because the app reads websites, not Wikipedia.

Uses the app's own polite fetcher (robots.txt, honest user agent). One visit per company; only text is kept, locally.
    python ml_training/3_fetch_homepages.py [companies per industry]
"""
from __future__ import annotations

import gzip
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from labels import EXCLUDE, ROOT, classes

from signalstack.fetch import Fetcher
from signalstack.textutil import domain_of, html_to_text, page_meta

DATA = ROOT / "data" / "ml"
OUT = DATA / "homepages.jsonl"
f = Fetcher()


def read(job):
    cid, url, label = job
    try:
        r = f.get(url, tries=1, timeout=10)
        if not r.ok:
            return {"id": cid, "label": label, "error": r.error or str(r.status)}
        m = page_meta(r.text, r.final_url)
        return {"id": cid, "label": label, "domain": domain_of(r.final_url), "title": m["title"], "description": m["description"],
                "headings": m["headings"][:15], "text": html_to_text(r.text, 3000)}
    except Exception as e:  # noqa: BLE001 - one odd website must not stop the run
        return {"id": cid, "label": label, "error": type(e).__name__}


def main(per_class: int):
    d = json.loads(gzip.open(DATA / "facts.json.gz", "rt", encoding="utf-8").read())
    done = {json.loads(line)["id"] for line in OUT.open(encoding="utf-8")} if OUT.exists() else set()
    by: dict[str, list] = {}
    for cid, homes in d["home"].items():
        raws = [i.replace("_", " ") for i in d["industry"].get(cid, [])]
        k = classes(raws)
        if len(k) == 1 and not EXCLUDE.search(" ".join(raws)) and homes[0].startswith("http") and "archive.org" not in homes[0]:
            by.setdefault(k[0], []).append((cid, homes[0], k[0]))
    rng = random.Random(7)
    jobs = [j for k in sorted(by) for j in rng.sample(sorted(by[k]), min(per_class, len(by[k]))) if j[0] not in done]
    rng.shuffle(jobs)
    t0, ok = time.time(), 0
    print(len(jobs), "homepages to read", flush=True)
    with OUT.open("a", encoding="utf-8") as out, ThreadPoolExecutor(24) as ex:
        for n, fut in enumerate(as_completed([ex.submit(read, j) for j in jobs]), 1):
            row = fut.result()
            ok += "error" not in row
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            if n % 200 == 0:
                out.flush()
                print(f"{n}/{len(jobs)}, readable {ok}, {time.time() - t0:.0f}s", flush=True)
    print(f"done: {ok} readable of {len(jobs)}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 110)
