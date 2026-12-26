"""Who is this record about: us, one of our competitors, or the market in general?

This is decided from the source and the text, never by the language model. A review collected from a competitor's app page is
about that competitor, whatever a model says. The answer is given to the model, and afterwards the model's note is checked
against it, so a complaint about a competitor can never be explained as a complaint about our own product.
"""
from __future__ import annotations

import re
from functools import lru_cache

from . import company_kb
from .embed import _pieces

REVIEW_TYPES = ("appstore_reviews",)
_SERVICE = (r"(?:app|ui|ux|platform|website|site|service|services|support|interface|navigation|customers?|users?|clients?|product|"
            r"products|feature|features|pricing|fees|charges|reputation|brand|team|menu|checkout|delivery|dashboard|terminal)")


def name_variants(name: str, domain: str = "") -> list[str]:
    out = [name.strip()]
    base = re.sub(r"\b(inc|ltd|limited|pvt|private|llc|corp|corporation|technologies|india|co)\b\.?", "", name, flags=re.I).strip(" ,.")
    if len(base) > 2:
        out.append(base)
    stem = (domain or "").split(".")[0]
    if len(stem) > 3:
        out.append(stem)
    return list(dict.fromkeys(x for x in out if x))


def mentions(text: str, names: list[str]) -> int:
    """How often is the company named? "Swiggy's Instamart" is Swiggy Instamart, but a "Honda Elevate" is not the app Elevate."""
    def count(name: str) -> int:
        found = [m.start() for m in _name_rx(name).finditer(text or "")]
        return 0 if any(_others_product(text, at, name) for at in found) else len(found)
    return max(map(count, names), default=0)


@lru_cache(maxsize=4096)
def _name_rx(name: str) -> re.Pattern:
    words = r"(?:['’]s)?\s+".join(re.escape(w) for w in name.split())
    return re.compile(rf"(?<![a-z0-9]){words}(?![a-z0-9])", re.I)


def _others_product(text: str, at: int, name: str) -> bool:
    """Is a one-word name another company's product ("Honda Elevate", "MarQ by Flipkart")? The word next to it is then a known company."""
    if " " in name:
        return False
    after = re.match(r"\s+by\s+([A-Z][A-Za-z0-9&-]{2,})", text[at + len(name):])
    if after and after.group(1).lower() != name.lower() and company_kb.find(after.group(1)):
        return True
    before = re.search(r"([A-Z][A-Za-z0-9&-]{2,}) $", text[:at])
    if not before or before.group(1).lower() in (name.lower(), "rival"):
        return False
    kb = company_kb.find(before.group(1))
    return bool(kb and kb["name"].lower() == before.group(1).lower() and len(_pieces(before.group(1).lower())) == 1)


def detect(item: dict, own: dict, competitors: dict[int, str], source: dict | None = None) -> dict:
    """-> {"kind": "own" | "competitor" | "market" | "internal", "name": str, "how": plain-English reason}"""
    source = source or {}
    text = f"{item.get('title') or ''}. {item.get('snippet') or ''}"
    own_names = name_variants(own.get("name", ""), own.get("domain", ""))
    comp = competitors.get(item.get("competitor_id")) if item.get("competitor_id") else None
    if item.get("category") == "internal" or source.get("type") == "upload":
        return {"kind": "internal", "name": own.get("name", ""), "how": "comes from your own uploaded file"}
    if source.get("type") in REVIEW_TYPES or str(item.get("publisher") or "").startswith("App Store review"):
        if comp:
            return {"kind": "competitor", "name": comp, "how": f"it is a review on {comp}'s app page"}
        return {"kind": "own", "name": own.get("name", ""), "how": f"it is a review on {own.get('name', '')}'s app page"}
    if source.get("type") in ("webpage", "site_updates") and comp:
        return {"kind": "competitor", "name": comp, "how": f"it comes from {comp}'s own website"}
    n_own = mentions(text, own_names)
    named = [(mentions(text, name_variants(n)), n) for n in competitors.values()]
    n_comp, best = max(named, default=(0, ""))
    if comp and mentions(text, name_variants(comp)) >= max(1, n_comp):
        n_comp, best = mentions(text, name_variants(comp)), comp
    title = item.get("title") or ""
    if n_own and n_comp:  # both are named: the one in the headline, else the one named more often
        own_t, comp_t = mentions(title, own_names), mentions(title, name_variants(best))
        if own_t != comp_t:
            n_own, n_comp = (1, 0) if own_t > comp_t else (0, 1)
    if n_own and n_own >= n_comp:
        return {"kind": "own", "name": own.get("name", ""), "how": f"the text names {own.get('name', '')}"}
    if n_comp:
        return {"kind": "competitor", "name": best, "how": f"the text names {best}"}
    return {"kind": "market", "name": "the market", "how": "no tracked company is named"}


def mixed_up(note: str, subject: dict, own_name: str) -> bool:
    """True when a note blames or credits our own product for something said about a competitor."""
    if subject.get("kind") != "competitor" or not note:
        return False
    own = "|".join(re.escape(n) for n in name_variants(own_name))
    poss = rf"(?:{own})(?:['’]s)?"
    pats = (
        rf"\b(?:feedback|complaints?|reviews?|criticism|dissatisfaction|frustration|comments?|issues?|problems?|bugs?|praise)\s+"
        rf"(?:on|about|with|of|for|against|regarding)\s+(?:the\s+)?{poss}(?:\s+\w+)?\s*{_SERVICE}?",
        rf"\b(?:users?|customers?|clients?|traders?|reviewers?)\s+(?:of|on)\s+{poss}\s+(?:complain|report|find|dislike|are unhappy)",
        rf"\b{poss}\s+(?:\w+\s+)?{_SERVICE}\s+(?:is|are|was|were|has|have)\s+(?:being\s+)?(?:criticised|criticized|poor|bad|confusing|"
        rf"slow|buggy|failing|unintuitive|disliked|down)",
    )
    return any(re.search(p, note, re.I) for p in pats)
