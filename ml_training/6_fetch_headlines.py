"""Step 6 - collect real headlines for every kind of event, from the same public news feed that the app reads.

Each event is searched with a few phrases in different industries, so the model sees many ways to say the same thing. The search phrase is
only a hint: the label is decided in step 7. Headlines stay on this computer; only the trained numbers are part of the project.
    python ml_training/6_fetch_headlines.py
"""
from __future__ import annotations

import json
import random
import sys

from labels import ROOT

from signalstack import adapters

OUT = ROOT / "data" / "ml" / "headlines.jsonl"
FIELDS = ["airline", "bank", "food", "hospital", "software", "retail", "car maker", "telecom", "hotel", "energy", "clothing", "education", "insurance", "gaming",
          "logistics", "real estate", "beauty", "media"]
PHRASES = {
    "price_up": ["prices rise", "raises fees", "costs surge", "prices expected to stay high", "inflation squeezes households", "becomes more expensive"],
    "price_down": ["cuts prices", "discount sale", "prices fall", "price war", "cheaper than before"],
    "rule": ["new rules", "regulator proposes changes", "government policy", "reforms what changes", "compliance deadline", "guidelines issued"],
    "penalty": ["fined by regulator", "lawsuit filed", "court orders", "investigation into", "arbitration claim", "licence cancelled"],
    "approval": ["gets licence", "receives regulatory approval", "authorised to operate", "wins clearance"],
    "launch": ["launches new", "unveils", "goes live", "introduces service", "now available", "rolls out feature"],
    "partnership": ["partners with", "teams up", "signs agreement with", "collaboration announced"],
    "expansion": ["expands to", "opens new store", "enters market", "to set up plant", "commits to manufacturing"],
    "funding": ["raises funding", "secures investment", "seed round", "in talks to invest at valuation"],
    "ipo": ["files for IPO", "public listing plans", "IPO opens"],
    "takeover": ["acquires", "merger talks", "takeover bid", "buys majority stake"],
    "layoffs": ["layoffs", "cuts jobs", "to reduce workforce"],
    "leadership": ["appoints new CEO", "steps down", "names chief financial officer"],
    "shutdown": ["shuts down", "closes stores", "exits market", "files for bankruptcy"],
    "outage": ["outage users report", "data breach", "recall safety", "vulnerabilities found"],
    "results_up": ["profit rises quarter", "revenue grows", "record sales"],
    "results_down": ["profit falls quarter", "loss widens", "sales decline"],
    "demand_up": ["demand grows", "market to reach billion", "boom in bookings", "adoption rises"],
    "demand_down": ["demand slows", "shipments expected to fall", "fewer customers", "losing steam"],
    "shares": ["shares fall", "stock price target", "stock a buy"],
    "study": ["survey finds", "report reveals", "consumer trends study"],
    "technology": ["uses AI", "automation robots", "AI agents"],
    "complaint": ["customers complain", "backlash over", "scam warning", "angry customers"],
    "opinion": ["opinion why", "must act", "lessons from", "the future of"],
    "guide": ["best of 2027", "how to choose", "tips for"],
    "interview": ["CEO interview", "founder story", "says chief executive"],
    "plans": ["plans to", "targets growth by 2030", "outlook 2027 strategy"],
    "campaign": ["new ad campaign", "brand ambassador", "sponsorship deal"],
    "award": ["wins award", "named best", "ranked top"],
    "shortage": ["shortage", "supply crunch", "supply chain disruption"],
    "rates": ["interest rate decision", "central bank rate cut"],
    "none": ["festival", "politics election", "weather", "film release", "cricket match", "crime police", "temple", "recipe"],
}


def main() -> None:
    rng = random.Random(3)
    jobs = [(event, f"{field} {phrase}" if event != "none" else phrase) for event, phrases in PHRASES.items() for phrase in phrases
            for field in (rng.sample(FIELDS, 2) if event != "none" else [""])]
    rng.shuffle(jobs)
    seen = set()
    with OUT.open("w", encoding="utf-8") as f:
        for n, (event, query) in enumerate(jobs):
            r = adapters.bing_news({"id": 0, "query": query.strip(), "url": None})
            for it in r.records:
                key = it["title"].lower()[:80]
                if key not in seen:
                    seen.add(key)
                    f.write(json.dumps({"hint": event, "query": query, "title": it["title"], "text": (it.get("snippet") or "")[:320]}, ensure_ascii=False) + "\n")
            f.flush()
            if n % 25 == 0:
                print(n, "of", len(jobs), len(seen), "headlines", r.status, file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
