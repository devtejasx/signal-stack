"""What changed since last week: this week's records compared with the week before, per topic, competitor and mood.

News feeds hand out mostly their newest articles, so simply counting would make every topic look like it is growing. Therefore
shares are compared, not counts ("12 of 30 reviews are complaints, the week before 5 of 28"), and a change is only reported
when it is too large to be chance (two-proportion test, about 95 % sure).
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta, timezone

from . import db

WEEKS = 8
TOPIC = {"regulation": "Rules & legal", "pricing": "Prices & costs", "acquisition": "Deals", "product_launch": "Launches", "funding": "Funding",
         "partnership": "Partnerships", "expansion": "Growth & closures", "people": "Hiring & layoffs", "complaint": "Complaints",
         "demand_data": "Demand & numbers", "technology": "Technology", "other": "Other news"}


def _is_complaint(i: dict) -> bool:
    if (i["title"] or "").startswith("★"):
        return i["title"][1:2] in ("1", "2")
    return i["topic"] == "complaint"


def _when(i: dict) -> datetime | None:
    try:
        d = datetime.fromisoformat(i["published_at"] or i["discovered_at"])
    except (TypeError, ValueError):
        return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def _verdict(now: int, of_now: int, before: int, of_before: int) -> str:
    """up | down | same: is the share clearly different from the week before?"""
    if min(of_now, of_before) < 15 or now + before < 6:
        return "same"
    p1, p0 = now / of_now, before / of_before
    p = (now + before) / (of_now + of_before)
    se = (p * (1 - p) * (1 / of_now + 1 / of_before)) ** 0.5
    if not se or abs(p1 - p0) / se < 1.96:
        return "same"
    return "up" if p1 > p0 else "down"


def weekly(company_id: int, end: datetime | None = None) -> dict:
    items = db.q("SELECT i.id, i.title, i.url, i.publisher, i.topic, i.sentiment, i.polarity, i.subject, i.subject_name, i.significant, i.score, "
                 "i.published_at, i.discovered_at, i.corroborations, k.name AS competitor FROM items i LEFT JOIN competitors k ON "
                 "k.id=i.competitor_id WHERE i.company_id=? AND i.dup_of IS NULL AND i.category != 'internal'", (company_id,))
    dated = [(w, i) for i in items if (w := _when(i))]
    if not dated:
        return {"ready": False, "lines": [], "topics": [], "competitors": [], "new": [], "weeks": []}
    end = end or datetime.now(timezone.utc)
    newest = max(w for w, _ in dated if w <= end + timedelta(days=1)) if any(w <= end + timedelta(days=1) for w, _ in dated) else end
    stale = (end - newest).days
    if stale > 7:  # nothing collected lately: compare the last two weeks we do have, and say so
        end = newest + timedelta(minutes=1)

    def week(w: datetime) -> int:
        return int((end - w).total_seconds() // (7 * 86400)) if w <= end else 0

    series: dict[tuple, list[int]] = defaultdict(lambda: [0] * WEEKS)
    base: dict[tuple, list[int]] = defaultdict(lambda: [0] * WEEKS)  # what each share is a share of
    this, last = [], []
    for w, i in dated:
        n = week(w)
        if n >= WEEKS:
            continue
        slot = WEEKS - 1 - n
        review = (i["title"] or "").startswith("★")
        if not review:
            base["news"][slot] += 1
            series["topic", i["topic"] or "other"][slot] += 1
        if i["subject"] == "competitor" and i["subject_name"]:
            series["competitor", i["subject_name"]][slot] += not review
            base["reviews", i["subject_name"]][slot] += review
            if review and _is_complaint(i):
                series["complaint", i["subject_name"]][slot] += 1
        if i["subject"] == "own":
            series["own", "all"][slot] += not review
            base["reviews", "own"][slot] += review
            if review and _is_complaint(i):
                series["own", "complaints"][slot] += 1
        (this if n == 0 else last if n == 1 else []).append(i)

    def rows(kind: str) -> list[dict]:
        out = []
        for (t, k), s in series.items():
            if t == kind and s[-1] + s[-2] > 0:
                b = base["reviews", k] if kind == "complaint" else base["reviews", "own"] if k == "complaints" else base["news"]
                out.append({"key": k, "label": TOPIC.get(k, k), "weeks": s, "now": s[-1], "before": s[-2], "of_now": b[-1], "of_before": b[-2],
                            "unit": "reviews" if b is not base["news"] else "news", "verdict": _verdict(s[-1], b[-1], s[-2], b[-2])})
        return sorted(out, key=lambda r: (r["verdict"] == "same", -abs(r["now"] - r["before"]), -r["now"]))

    comp, topics, complaints, own = rows("competitor"), rows("topic"), rows("complaint"), rows("own")
    lines = []

    def add(r: dict, up: str, down: str, tone_up: str = "neutral"):
        if r["verdict"] != "same":
            word = "up" if r["verdict"] == "up" else "down"
            lines.append({"text": (up if word == "up" else down), "now": r["now"], "before": r["before"], "of_now": r["of_now"],
                          "of_before": r["of_before"], "unit": r["unit"], "dir": word,
                          "tone": tone_up if word == "up" else "neutral"})
    for r in own:
        if r["key"] == "complaints":
            add(r, "Complaints about you are going up", "Complaints about you are going down", "bad")
        else:
            add(r, "You are in the news more", "You are in the news less")
    for r in complaints:
        add(r, f"Complaints about {r['key']} are going up", f"Complaints about {r['key']} are going down", "good")
    for r in comp:
        add(r, f"More news about {r['key']}", f"Less news about {r['key']}")
    for r in topics:
        add(r, f"More about {r['label'].lower()}", f"Less about {r['label'].lower()}")
    moods = [[i["sentiment"] for i in g if i["sentiment"] is not None and i["subject"] == "own"] for g in (this, last)]
    mood = None
    if min(map(len, moods)) >= 5:
        a, b = (sum(m) / len(m) for m in moods)
        if abs(a - b) >= 0.15:
            mood = "better" if a > b else "worse"
            lines.insert(0, {"text": f"The mood around you is getting {mood}", "now": None, "before": None, "dir": "up" if a > b else "down",
                             "tone": "good" if a > b else "bad"})
    seen = {(i["subject_name"], i["topic"]) for w, i in dated if week(w) >= 1}
    fresh = [i for i in this if i["significant"] and (i["subject_name"], i["topic"]) not in seen]
    starts = [(end - timedelta(days=7 * (WEEKS - n))).strftime("%d %b") for n in range(WEEKS)]
    return {"ready": True, "until": end.date().isoformat(), "stale_days": stale if stale > 7 else 0, "this_week": len(this), "last_week": len(last),
            "lines": lines[:8], "topics": topics[:8], "competitors": comp[:8], "complaints": complaints[:6], "own": own,
            "new": sorted(fresh, key=lambda i: -(i["score"] or 0))[:5], "weeks": starts,
            "top": sorted((i for i in this if i["significant"]), key=lambda i: -(i["score"] or 0))[:5]}


def markdown(c: dict) -> str:
    if not c.get("ready"):
        return ""
    if not c["lines"]:
        return (f"No clear change: {c['this_week']} records this week and {c['last_week']} the week before, spread much like before.")
    return "\n".join(f"- {'▲' if x['dir'] == 'up' else '▼'} **{x['text']}**" + (f" ({x['now']} of {x['of_now']} {x['unit']}, the week before {x['before']} of {x['of_before']})" if x["now"] is not None else "")
                     for x in c["lines"][:5])
