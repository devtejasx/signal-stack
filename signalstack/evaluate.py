"""Accuracy test against answers marked by a person.

evals/sample.json holds 100 real records, frozen. On the page /accuracy a person marks for each one: who is it about, is it important
for that company, and does our explanation match the source? The system's own answers to the first two are hidden while marking.
Then the current code is scored on the same records, next to the version before the fixes.

evals/ai_marks.json holds a first pass by an AI assistant. It is shown under its own heading until a person has marked 20 items, and the
two are never mixed.

evals/new_items.json is the harder test: news of companies that nobody had looked at while the rules were written. An AI assistant marked
each item first, then judged the old and the new explanation in random order without knowing which was which.

    python -m signalstack.evaluate            print the scores
    python -m signalstack.evaluate --sample   build the sample again (only before marking has started)
"""
from __future__ import annotations

import json
import random
import shutil
import sys
import tempfile
from pathlib import Path

from . import config, db

SAMPLE = config.ROOT / "evals" / "sample.json"
AI_MARKS = config.ROOT / "evals" / "ai_marks.json"
NEW_ITEMS = config.ROOT / "evals" / "new_items.json"
RANKING = config.ROOT / "evals" / "ranking_test.json"


def sample() -> list[dict]:
    return json.loads(SAMPLE.read_text(encoding="utf-8")) if SAMPLE.exists() else []


def build_sample(n: int = 100) -> None:
    """Run on a copy of the demo database, offline: the notes to judge are the ones written by the built-in models."""
    from . import analysis
    from .ml import subject
    rows = db.q("SELECT i.*, c.name AS company, c.domain AS domain, s.type AS source_type, k.name AS competitor FROM items i JOIN companies c ON "
                "c.id=i.company_id LEFT JOIN sources s ON s.id=i.source_id LEFT JOIN competitors k ON k.id=i.competitor_id WHERE i.dup_of IS NULL "
                "AND i.category != 'internal' ORDER BY i.id")
    old = {r["id"]: {"important": int(bool(r["significant"])), "about": "competitor" if r["competitor_id"] else "market"} for r in rows}
    noted = [r for r in rows if r["analysed_by"]]
    plain = [r for r in rows if not r["analysed_by"]]
    rng = random.Random(11)
    pick = rng.sample(noted, min(65, len(noted))) + rng.sample(plain, min(n - 65, len(plain)))
    rng.shuffle(pick)
    for cid in {r["company_id"] for r in rows}:
        analysis.score_items(cid)
    fresh = {r["id"]: r for r in db.q("SELECT * FROM items")}
    out = []
    for r in pick:
        it = fresh[r["id"]]
        comps = {c["id"]: c["name"] for c in db.q("SELECT id, name FROM competitors WHERE company_id=? AND status='approved'", (r["company_id"],))}
        about = subject.detect(it, {"name": r["company"], "domain": r["domain"]}, comps, {"type": r["source_type"]})
        from .profile import get_profile
        note = analysis._rule_interpretation(r["company_id"], it, get_profile(r["company_id"]), about, r["company"])["interpretation"]
        out.append({"id": r["url_hash"][:16], "item_id": r["id"], "company": r["company"], "title": r["title"], "text": r["snippet"], "url": r["url"],
                    "publisher": r["publisher"], "date": (r["published_at"] or "")[:10], "note": note["why_it_matters"], "before": old[r["id"]]})
    SAMPLE.parent.mkdir(exist_ok=True)
    SAMPLE.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(out), "records ->", SAMPLE)


def now_answers(rows: list[dict]) -> dict[str, dict]:
    """What the current code says about the sample (the demo database holds the same records)."""
    found = {}
    for r in rows:
        it = db.one("SELECT subject, significant FROM items WHERE id=? AND title=?", (r["item_id"], r["title"]))
        if it:
            found[r["id"]] = {"important": int(bool(it["significant"])), "about": it["subject"] or "market"}
    return found


def _importance(pairs: list[tuple[int, int]]) -> dict:
    tp = sum(p and t for p, t in pairs)
    said, real = sum(p for p, _ in pairs), sum(t for _, t in pairs)
    return {"right": sum(p == t for p, t in pairs) / len(pairs), "precision": tp / said if said else None, "recall": tp / real if real else None}


def ai_results() -> dict:
    """Scores against the AI assistant's marks: a rough check, not a replacement for a person's."""
    return results(json.loads(AI_MARKS.read_text(encoding="utf-8"))["marks"]) if AI_MARKS.exists() else {}


def new_items() -> dict:
    """Old and new explanations on companies the rules had never seen (blind test, marked by an AI assistant)."""
    if not NEW_ITEMS.exists():
        return {}
    d = json.loads(NEW_ITEMS.read_text(encoding="utf-8"))
    out = {"companies": d["companies"], "date": d["date"], "n": len(d["items"])}
    for name in ("before", "now"):
        rows = [(r, r[name]) for r in d["items"]]
        shown = [a["right"] for _, a in rows if a["important"]]
        out[name] = {"note": sum(a["right"] for _, a in rows) / len(rows), "note_important": sum(shown) / len(shown) if shown else None,
                     "about": sum(a["about"] == r["about"] for r, a in rows) / len(rows),
                     **_importance([(a["important"], r["important"]) for r, a in rows])}
    return out


def ranking_test() -> dict:
    """Which news comes first, and are the competitors right? Old and new version on six companies nobody had looked at (marked by an AI assistant)."""
    if not RANKING.exists():
        return {}
    d = json.loads(RANKING.read_text(encoding="utf-8"))

    def share(rows: list[int]) -> float | None:
        return sum(rows) / len(rows) if rows else None
    out = {"companies": d["companies"], "industry": d["industry"]}
    for name in ("before", "now"):
        seen = [x for x in d["news"] if x[f"place_{name}"] is not None]
        out[name] = {"top10": share([x["important"] for x in seen]), "top5": share([x["important"] for x in seen if x[f"place_{name}"] < 5]),
                     "competitors": share([x["right"] for x in d["competitors"] if x[name]]), "industry": d["industry"][name] / d["industry"]["companies"]}
    return out


def results(marks: dict[str, dict] | None = None) -> dict:
    """Scores against a person's marks, or against the marks that are passed in."""
    rows = sample()
    if marks is None:
        marks = {m["sample_id"]: m for m in db.q("SELECT * FROM labels")}
    done = [r for r in rows if r["id"] in marks]
    out = {"total": len(rows), "marked": len(done), "ready": len(done) >= 20}
    if not done:
        return out
    now = now_answers(done)
    for name, ans in (("before", {r["id"]: r["before"] for r in done}), ("now", now)):
        have = [r for r in done if r["id"] in ans]
        if have:
            out[name] = {"n": len(have), "about": sum(ans[r["id"]]["about"] == marks[r["id"]]["subject"] for r in have) / len(have),
                         **_importance([(ans[r["id"]]["important"], marks[r["id"]]["important"]) for r in have])}
    judged = [marks[r["id"]]["supported"] for r in done if marks[r["id"]].get("supported", -1) >= 0]
    if judged:
        out["note_ok"], out["note_n"] = sum(judged) / len(judged), len(judged)
    shown = [marks[r["id"]]["supported"] for r in done if r["id"] in now and now[r["id"]]["important"] and marks[r["id"]].get("supported", -1) >= 0]
    if shown:
        out["note_ok_important"] = sum(shown) / len(shown)
    out["wrong"] = [{**r, "ours": now[r["id"]], "yours": marks[r["id"]]} for r in done if r["id"] in now and
                    now[r["id"]]["about"] != marks[r["id"]]["subject"]][:10]
    return out


def main() -> None:
    db.init_db()
    if "--sample" in sys.argv:
        if db.scalar("SELECT COUNT(*) FROM labels"):
            raise SystemExit("Marking has already started; a new sample would make those answers useless.")
        build_sample()
        return
    for who, r in (("a person", results()), ("an AI assistant", ai_results())):
        print("Marked by", who, json.dumps({k: v for k, v in r.items() if k != "wrong"}, indent=1))
    print("New companies", json.dumps(new_items(), indent=1), json.dumps(ranking_test(), indent=1))


if __name__ == "__main__":
    if "--sample" in sys.argv:  # work on a copy, so the demo data stays as it is
        tmp = Path(tempfile.mkdtemp()) / "sample.db"
        shutil.copy(config.SEED_DB, tmp)
        config.DB_PATH = tmp
        config.LLM_PROVIDER = "none"
    main()
