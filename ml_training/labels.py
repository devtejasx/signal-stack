"""Shared by the training steps: turns the raw industry names of a company into one of our industries."""
from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from signalstack.ml.industries import INDUSTRIES  # noqa: E402

RX = {k: re.compile(r"\b(?:" + v["raw"] + ")", re.I) for k, v in INDUSTRIES.items()}
# When one raw name fits several industries, the more specific one wins ("Health insurance" -> insurance).
SPECIFIC = ["insurance", "restaurants", "cybersecurity", "marketing_ads", "aviation_defence", "travel_hotels", "ecommerce", "energy",
            "pharma_biotech", "payments_banking", "investing", "property_construction", "agriculture", "games_toys", "telecom",
            "fashion_beauty", "it_services", "food_drink", "education", "healthcare", "automotive", "transport_logistics",
            "media_entertainment", "software", "electronics", "chemicals_mining", "retail", "internet", "industrial", "professional"]
assert set(SPECIFIC) == set(INDUSTRIES)
EXCLUDE = re.compile(r"pornograph|escort|sex ", re.I)


def one(raw: str) -> str | None:
    return next((k for k in SPECIFIC if RX[k].search(raw)), None)


def classes(raws: list[str]) -> list[str]:
    """All our industries this company fits, most frequent first."""
    c = Counter(k for k in map(one, raws) if k)
    return [k for k, _ in c.most_common()]


def facts_text(r: dict) -> str:
    """Everything DBpedia says about a company, except the industry field itself (that is the answer)."""
    return f"{r['name']}. {r['description']}. {', '.join(r['products'])}. {'. '.join(r['categories'][:12])}"
