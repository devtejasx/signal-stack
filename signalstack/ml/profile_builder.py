"""Builds a company profile without any language model: from website text when there is some, and from less when there is not.

Every choice here is an inference, so the caller stores it as an assumption the user can correct. Only text that was really
fetched is stored as a fact.
"""
from __future__ import annotations

import re

import numpy as np

from ..textutil import clean_ws, key_phrases, tokens, truncate
from . import industry, niches
from .embed import embed
from .industries import INDUSTRIES, watch_list

_BUTTON = re.compile(r"^(get started|sign ?(up|in)|log ?in|learn more|read more|contact( us)?|book (a )?demo|try (it )?(now|free)|download|"
                     r"subscribe|follow us|menu|home|careers?|faqs?|blog|news|press|about( us)?|privacy|terms|cookies?|help|support|search|"
                     r"language|cart|account|our (story|team|mission|vision|values)|resources|company|quick links|testimonials?)\b.{0,12}$", re.I)
_JUNK = re.compile(r"cookie|javascript|browser|captcha|access denied|forbidden|page not found|404|just a moment|enable js|copyright|"
                   r"all rights reserved|domain (is )?for sale|coming soon|under construction", re.I)
MODELS_OF_BUSINESS = {
    "Sells software by subscription": "software as a service subscription plans per month per user free trial platform for teams",
    "Marketplace that connects buyers and sellers": "marketplace connecting buyers and sellers, partners, commission on each order",
    "Sells products to consumers": "shop online buy products add to cart free shipping new arrivals collection",
    "Sells products to businesses": "industrial products manufacturer supplier distributors request a quote specifications",
    "Services for businesses": "consulting services for clients, case studies, our expertise, talk to our experts",
    "Financial services (fees, interest or commission)": "accounts loans investing trading brokerage interest rates fees cards",
    "Advertising and media": "news articles videos shows advertise with us audience publishers",
    "Courses and training (fees)": "courses admission students learn certificates fees classes",
    "Bookings and travel": "book tickets hotels flights rooms reservation destinations",
    "Healthcare services": "patients doctors appointment treatment clinic care",
}
SEGMENTS = ["small businesses", "enterprises", "startups", "developers", "students", "parents", "teachers", "patients", "doctors",
            "hospitals", "retailers", "restaurants", "farmers", "investors", "traders", "travellers", "travelers", "drivers", "sellers",
            "merchants", "creators", "marketers", "designers", "freelancers", "agencies", "banks", "governments", "manufacturers",
            "homeowners", "gamers", "women", "men", "kids", "families", "job seekers", "recruiters", "schools", "universities",
            "sales teams", "finance teams", "hr teams", "engineering teams", "publishers", "nonprofits"]


def is_junk(text: str) -> bool:
    return len(text or "") < 400 and bool(_JUNK.search(text or ""))


def describe(title: str, description: str, headings: list[str], text: str) -> str:
    """The text the industry model reads; the training script builds exactly the same."""
    return f"{title}. {description}. {'. '.join(headings[:10])}. {text[:1500]}"


def guess_industry(text: str, known: str | None = None) -> list[tuple[str, float]]:
    pred = industry.predict([text])[0]
    if known in INDUSTRIES:  # The built-in company list counts as much as our model, not more: it calls the eyewear shop Lenskart a manufacturer.
        pred = sorted(((k, (p + (k == known)) / 2) for k, p in pred), key=lambda x: -x[1])
    return pred


def best_summary(name: str, description: str, about: str, text: str) -> tuple[str, str]:
    """-> (summary, where it came from)"""
    d = clean_ws(description)
    if len(d) >= 50 and not is_junk(d):
        return truncate(d, 420), "website"
    if about:
        return truncate(about, 420), "company list"
    if text and not is_junk(text):
        parts = [y for x in text.splitlines() for y in ([x] if len(x) <= 320 else re.split(r"(?<=[.!?])\s+", x))]
        lines = [x for x in parts if 45 <= len(x) <= 320 and not _JUNK.search(x)][:60]
        if lines:
            E = embed(lines)
            centre = E.mean(0)
            named = np.array([0.15 if name.lower() in x.lower() else 0 for x in lines])
            early = np.linspace(0.1, 0, len(lines))
            order = np.argsort(-(E @ centre + named + early))[:2]
            return truncate(" ".join(lines[i] for i in sorted(order)), 420), "website"
    return "", ""


def brand_name(label: str, domain: str) -> str:
    """The name people use: "Groww Stocks, Mutual Fund, IPO" at groww.in is "Groww"."""
    stem = re.sub(r"[^a-z0-9]", "", domain.split(".")[0].lower())
    found = label.split()
    for n in range(1, min(len(found), 4) + 1):
        if re.sub(r"[^a-z0-9]", "", "".join(found[:n]).lower()) == stem:
            return " ".join(found[:n]).strip(" :-–|,")
    brand = re.split(r"\s*[:\-–|,•]\s*", label)[0].strip()
    return brand if 2 < len(brand) <= 28 else stem.title()


def offerings(headings: list[str], nav: list[str], name: str, doc: str, n: int = 8) -> list[str]:
    seen, cand = set(), []
    for h in [*headings, *nav]:
        h = clean_ws(h).strip(" .:!→>")
        k = h.lower()
        if 4 <= len(h) <= 60 and 1 <= len(h.split()) <= 7 and k not in seen and not _BUTTON.match(h) and not _JUNK.search(h) \
                and not h.endswith("?") and k != name.lower() and tokens(h):
            seen.add(k)
            cand.append(h)
    if not cand:
        return []
    s = (embed(cand) @ embed([doc])[0])
    return [cand[i] for i in np.argsort(-s)[:n] if s[i] > 0.3]


def segments(text: str) -> list[str]:
    low = text.lower()
    hits = [(len(re.findall(rf"\b{re.escape(s)}\b", low)), s) for s in SEGMENTS]
    return [s.capitalize() for c, s in sorted(hits, key=lambda x: -x[0]) if c >= 2][:6]


_TYPICAL = {  # how companies of an industry usually earn money: a nudge, the text still decides
    "Sells software by subscription": ("software", "cybersecurity"), "Marketplace that connects buyers and sellers": ("restaurants", "ecommerce"),
    "Sells products to consumers": ("retail", "food_drink", "fashion_beauty", "games_toys", "automotive", "electronics"),
    "Sells products to businesses": ("industrial", "chemicals_mining", "agriculture", "aviation_defence", "energy"),
    "Services for businesses": ("it_services", "professional", "marketing_ads", "transport_logistics", "property_construction"),
    "Financial services (fees, interest or commission)": ("payments_banking", "investing", "insurance"),
    "Advertising and media": ("media_entertainment", "internet"), "Courses and training (fees)": ("education",),
    "Bookings and travel": ("travel_hotels",), "Healthcare services": ("healthcare",)}


def business_model(doc: str, industry_key: str = "") -> str:
    names = list(MODELS_OF_BUSINESS)
    s = embed([MODELS_OF_BUSINESS[k] for k in names]) @ embed([doc])[0]
    s = s + np.array([0.15 if industry_key in _TYPICAL.get(k, ()) else 0 for k in names])
    return names[int(np.argmax(s))]


def keywords(texts: list[str], doc: str, name: str, search: list[str], n: int = 8) -> list[str]:
    """Short phrases for this company's market: from its own words when they fit the business, else from the industry guide."""
    own = {t for t in re.findall(r"[a-z]+", name.lower())}
    cand = [k for k in key_phrases(texts, 60) if " " in k and not set(k.split()) & own and len(k) < 40]
    out = list(search[:2])
    if cand:
        E = embed(cand)
        s = 0.5 * (E @ embed([doc])[0]) + 0.5 * (E @ embed(search).T).max(1)
        out += [cand[i] for i in np.argsort(-s) if s[i] > 0.42]
    out += search[2:]
    return list(dict.fromkeys(out))[:n]


def build(name: str, website: str, domain: str, *, title: str = "", description: str = "", headings: list[str] = (), nav: list[str] = (),
          texts: list[str] = (), countries: list[str] = (), known: dict | None = None, extra_about: str = "", apps: list[dict] = (),
          news: list[str] = ()) -> dict:
    """Profile fields plus how each was decided. Works with nothing but a name."""
    main_text = texts[0] if texts else ""
    about = extra_about or (known or {}).get("about", "")
    if len(main_text) < 250 and len(texts) > 1:  # an almost empty homepage: read the next page (often the app description) instead
        main_text = f"{main_text}\n{max(texts[1:], key=len)}"
    doc = describe(title, description, list(headings), main_text) if (main_text or description or title) else ""
    basis = doc if len(doc) > 80 else ""
    guess_text = " ".join(x for x in (basis, about) if x) or f"{name}. {re.sub(r'[^a-z]+', ' ', domain.split('.')[0].lower())}"
    ranked = guess_industry(guess_text, (known or {}).get("industry"))
    head = clean_ws(f"{title}. {description}")
    app = next((t for t in texts if apps and t.startswith(apps[0]["name"])), "") or (f"{apps[0]['name']}. {apps[0].get('genre') or ''}" if apps else "")
    niche = niches.choose({"head": "" if is_junk(head) else head, "app": app[:700], "about": extra_about[:500], "known": (known or {}).get("about", "")[:300],
                           "headings": ". ".join(headings[:10]), "body": (texts[0] if texts else "")[:800], "news": " ".join(news[:6])}, dict(ranked))
    if niche and niche["score"] >= niches.UNSURE:
        ranked = niche["options"]
    else:
        niche = None
    top, p = ranked[0]
    if not basis and not about and main_text:
        guess_text = main_text
    lands = list(dict.fromkeys(([known["country"]] if known and known.get("country") else []) + list(countries)))
    watch = watch_list(top, lands)
    if niche:
        watch = niches.watch_list(niche, watch, lands[0] if lands else "")
    summary, source = best_summary(name, description, about, main_text)
    return {
        "name": name, "website": website, "domain": domain,
        "summary": summary or f"We could not read enough about {name} yet. Judging by what we found, it may be in {(niche or INDUSTRIES[top])['label'].lower()}.",
        "summary_source": source or "guess",
        "industry": (niche or INDUSTRIES[top])["label"], "industry_key": top, "niche": niche["label"] if niche else "", "industry_confidence": round(p, 2),
        "industry_options": [[k, round(q, 3)] for k, q in ranked[:3]],
        "business_model": business_model(guess_text, top),
        "offerings": offerings(list(headings), list(nav), name, guess_text),
        "customer_segments": segments(" ".join(texts)),
        "geographies": lands[:8],
        "value_props": [h for h in headings if re.search(r"\b(best|trusted|leading|#1|no\.? ?1|expert|free|fast|easy|save|award)", h, re.I)][:5],
        "revenue_streams": [], "category_keywords": keywords(list(texts), guess_text, name, watch["search"]),
        "customer_problem_queries": watch["pain"], "market_topics": watch["market"], "regulatory_topics": watch["rules"],
        "competitor_candidates": [], "publications": [], "intelligence": {},
    }
