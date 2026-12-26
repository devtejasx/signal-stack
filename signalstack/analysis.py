"""Intelligence analysis and ranking.

Three measures are kept deliberately separate (and never merged with the AI's confidence):
    credibility        - how reliable the *source* is (publisher / source-type prior)
    evidence_strength  - how well the *claim* is evidenced (primary source, corroboration)
    relevance          - how strategically relevant it is to *this* company (TF-IDF vs profile + entities)
The rank score combines relevance, impact, urgency, credibility, recency and novelty, and every
item stores a plain-English explanation of why it ranked where it did.

The LLM (if available) adds interpretation for the most important items: what happened (restricted
to the evidence), why it matters for this company, business area, opportunity/threat, urgency and what
to consider doing. Interpretation is stored separately from evidence and labelled as such.
"""
from __future__ import annotations

import json
import math
import re
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from . import config, db, llm
from .ml import events, ground, importance, insight, learn, subject
from .ml.embed import embed
from .jobs import JobContext
from .profile import FIELD_LABEL, get_profile, interest_document, profile_summary_for_prompt
from .textutil import STOP, age_days, domain_of, tokens, truncate

_vader = SentimentIntensityAnalyzer()
NOT_MATERIAL = 0.55
_EVERGREEN = re.compile(r"^(how (to|do|does|can|much)|what (is|are)\b|do you know how|top \d+|\d+ best|best \d+|list of|beginner)|step[- ]by[- ]step|"
                        r"share price live|direct[ -]plan|direct[ -]growth|\bguide\b|^comment on:", re.I)

THREAT_RX = re.compile(r"\b(ban|cap|restrict\w*|tighten\w*|crackdown|decline\w*|drop\w*|fall\w*|falls|cut\w*|halt\w*|"
                       r"suspend\w*|reject\w*|scam|fraud|lawsuit|fine[ds]?|penalt\w*|layoff\w*|loss\w*|delay\w*|"
                       r"shortage|risk\w*|warn\w*|slump|stricter|hike[sd]?|deport\w*|revok\w*|complain\w*|worst|poor)\b", re.I)
OPP_RX = re.compile(r"\b(growth|grow\w*|surge|rise|rising|record|boost\w*|new route|eas(e|es|ed|ing)|relax\w*|scholarship\w*|"
                    r"opportunit\w*|demand|expand\w*|increase\w*|launch\w*|partner\w*|funding|subsid\w*|incentive\w*|"
                    r"open(s|ed|ing)?|welcome\w*|wish|would love|please add|need)\b", re.I)
URGENT_RX = re.compile(r"\b(effective (immediately|from)|from (january|february|march|april|may|june|july|august|september|"
                       r"october|november|december)|deadline|immediately|with immediate effect|starting (today|next)|"
                       r"new rules?|announced today|breaking|urgent|this week|ban|suspend\w*)\b", re.I)

# Widely-recognised news publishers (credibility prior by publisher; generic, not per company).
TIER1 = ("reuters", "bloomberg", "ft.com", "financial times", "wsj", "wall street journal", "nytimes", "new york times",
         "bbc", "theguardian", "guardian", "economist", "apnews", "associated press", "cnbc", "forbes", "fortune",
         "economictimes", "economic times", "livemint", "mint", "business-standard", "business standard", "thehindu",
         "the hindu", "hindustantimes", "hindustan times", "indianexpress", "indian express", "timesofindia",
         "times of india", "moneycontrol", "ndtv", "indiatoday", "india today", "techcrunch", "theverge", "wired",
         "inc42", "yourstory", "entrackr", "the ken", "thepienews", "pie news", "icef", "university world news",
         "insidehighered", "times higher education", "timeshighereducation", "cnn", "washington post", "axios",
         "the print", "theprint", "scroll", "deccan herald", "financial express", "businessline", "the telegraph",
         "abc news", "cbc", "globe and mail", "sydney morning herald", "straits times", "south china morning post")

OWNERS = {"regulation": "Founder + Compliance", "pricing": "Founder + Growth", "acquisition": "Founder/CEO",
          "product_launch": "Product lead", "funding": "Founder/CEO", "partnership": "Partnerships/BD",
          "expansion": "Growth lead", "people": "Founder + HR", "complaint": "Customer success / Ops",
          "demand_data": "Marketing lead", "technology": "Product lead", "other": "Founder"}


def classify_topic(text: str) -> str:
    return events.detect(text)["topic"]


def read_event(it: dict, sub: dict, source_type: str = "") -> tuple[dict, str]:
    """What happened (see ml/events.py), and what part the company it is about plays in it."""
    title, text = it["title"] or "", it["snippet"] or ""
    found = events.detect(title, text, it.get("sentiment") or 0.0)
    names = subject.name_variants(sub["name"])
    if sub["kind"] == "own":
        found = {**found, "impact": max(found["impact"], 0.6)}  # news about ourselves matters more than the same news about others
    if title.startswith("★") or sub["kind"] not in ("competitor", "own") or sub["kind"] == "own" and found["event"] != "takeover":
        return found, "doer"
    if source_type in ("webpage", "site_updates") and not subject.mentions(title, names):
        event = "webpage" if source_type == "webpage" else "their_post"  # their own page does not need to name them
        topic, impact = events.EVENTS[event]
        return {**found, "event": event, "topic": topic, "impact": impact}, "doer"
    if found["event"] in ("discussion", "webpage"):
        return found, "doer"
    part = events.role(title, text, names, found)
    if found["event"] == "takeover" and part == "doer" and not subject.mentions(title, names) and events.buys_in(text, names):
        part = "buyer"
    if part == "buyer":
        topic, impact = events.EVENTS["buying"]
        return {**found, "event": "buying", "topic": topic, "impact": impact}, "doer"
    return found, "doer" if sub["kind"] == "own" else part


def publisher_credibility(source_cred: float, publisher: str, url: str, stype: str) -> float:
    d = "." + domain_of(url)
    if d.endswith((".gov", ".gov.uk", ".gc.ca", ".gov.au", ".gov.in", ".nic.in", ".europa.eu", ".gov.sg")):
        return 0.95
    if stype in ("bing_news", "gdelt", "rss"):
        pub = f"{publisher} {d}".lower()
        if any(t in pub for t in TIER1):
            return max(source_cred, 0.85)
        return min(source_cred, 0.6)
    return source_cred


def verification_for(stype: str, url: str, item: dict, credibility: float) -> str:
    d = "." + domain_of(url)
    if stype in ("webpage", "site_updates"):
        return "primary_source"
    if d.endswith((".gov", ".gov.uk", ".gc.ca", ".gov.au", ".gov.in", ".nic.in", ".europa.eu")):
        return "primary_source"
    if stype == "upload":
        return "internal"
    if stype in ("appstore_reviews", "stackexchange", "hn", "reddit"):
        return "user_generated"
    if item.get("corroborations", 0) >= 1:
        return "corroborated"
    return "reported" if credibility >= 0.7 else "unverified"


EVIDENCE = {"primary_source": 0.9, "corroborated": 0.8, "internal": 0.7, "reported": 0.6, "user_generated": 0.45,
            "unverified": 0.3}


def _entity_hits(text: str, names: list[str]) -> list[str]:
    low = text.lower()
    return [n for n in names if n and len(n) > 2 and re.search(rf"(?<![a-z0-9]){re.escape(n.lower())}(?![a-z0-9])", low)]


def score_items(company_id: int, item_ids: list[int] | None = None, ctx: JobContext | None = None) -> int:
    """Deterministic scoring for all (or given) items. Cheap; re-run after profile changes."""
    step = ctx.step if ctx else (lambda m: None)
    p = get_profile(company_id)
    company = db.one("SELECT * FROM companies WHERE id=?", (company_id,))
    ref = interest_document(company_id, p)
    comps = db.q("SELECT id, name FROM competitors WHERE company_id=? AND status='approved'", (company_id,))
    comp_names = [c["name"] for c in comps]
    geos = [g for g in p.get("geographies", []) if len(g) > 1]
    kw_terms = set(tokens(" ".join(p.get("category_keywords", []))))
    sources = {s["id"]: s for s in db.q("SELECT * FROM sources WHERE company_id=?", (company_id,))}
    items = db.q("SELECT * FROM items WHERE company_id=? ORDER BY id", (company_id,))
    if not items:
        return 0
    texts = [f"{i['title']}. {i['snippet'] or ''}" for i in items]
    # Facets: short, specific statements of what this company cares about. Matching a headline against each facet is
    # far more discriminative than matching it against one long profile document.
    facets: list[str] = []
    for k in ("category_keywords", "offerings", "customer_segments", "market_topics", "regulatory_topics",
              "customer_problem_queries", "value_props"):
        facets += [str(x) for x in p.get(k, []) or [] if str(x).strip()]
    for vals in (p.get("intelligence") or {}).values():
        facets += [v.get("text", "") if isinstance(v, dict) else str(v) for v in vals or []]
    facets = [f for f in dict.fromkeys(facets) if len(tokens(f)) >= 1] or [ref[:500]]
    vec = TfidfVectorizer(stop_words=list(STOP), ngram_range=(1, 2), sublinear_tf=True, max_features=60000, min_df=1)
    X = vec.fit_transform([ref, *texts, *facets])
    n_items = len(texts)
    Xi, Xf = X[1:1 + n_items], X[1 + n_items:]
    rel_raw = cosine_similarity(X[0], Xi).ravel()
    word_sims = cosine_similarity(Xi, Xf)
    # Meaning as well as shared words: "job cuts" should match a founder who wrote "layoffs". With dozens of facets the
    # best of many weak matches is often around 0.4, so only meaning above that counts. The two numbers were chosen by
    # comparing the ranking with 162 records a language model had judged important or not (AUC 0.65 with words only, 0.74 with
    # both). Those are not human judgements; the accuracy test (evaluate.py) is what checks this properly.
    meaning = np.clip((embed(texts) @ embed(facets).T - 0.4) / 0.6, 0, 1)
    facet_sims = word_sims + 0.8 * meaning
    item_sims = cosine_similarity(Xi)
    near_us = importance.closeness(texts, [i["title"] for i in items], importance.niche_of(p))
    targets = set(item_ids) if item_ids else None
    comp_by_id = {c["id"]: c["name"] for c in comps}
    rows: list[tuple[int, dict]] = []
    taste = learn.predict(company_id, items, texts)  # what the Useful / Not useful clicks say about each record
    n = 0
    for idx, it in enumerate(items):
        if targets is not None and it["id"] not in targets:
            continue
        src = sources.get(it["source_id"]) or {"type": "rss", "credibility_score": 0.5, "category": it["category"]}
        text = texts[idx]
        # --- relevance (strategic, company-specific)
        hits_company = _entity_hits(text, [company["name"], company["domain"].split(".")[0]])
        hits_comp = [n for n in comp_names if subject.mentions(text, [n])]
        about = subject.detect(it, company, comp_by_id, src)
        hits_geo = _entity_hits(text, geos)
        kw_overlap = len(kw_terms & set(tokens(text))) / max(1, min(6, len(kw_terms)))
        fs = sorted(facet_sims[idx].tolist(), reverse=True)
        top1, top3 = fs[0], sum(fs[:3]) / max(1, len(fs[:3]))
        best_facet = facets[int(facet_sims[idx].argmax())]
        rel = min(1.0, 0.9 * top1 + 0.6 * top3 + 1.5 * float(rel_raw[idx]) + 0.15 * min(1.0, kw_overlap)
                  + (0.3 if hits_company else 0) + (0.25 if hits_comp or about["kind"] == "competitor" else 0)
                  + (0.08 if hits_geo else 0) + (0.25 if it["category"] == "internal" else 0))
        # --- topic, sentiment
        sent = _vader.polarity_scores(text)["compound"]
        found, part = read_event({**it, "sentiment": sent}, about, src["type"])
        topic = found["topic"]
        # --- recency / novelty
        a = age_days(it["published_at"])
        recency = math.exp(-a / 10) if a is not None else 0.45
        earlier = [j for j in range(idx) if items[j]["id"] != it["dup_of"] and items[j]["dup_of"] != it["id"]]
        novelty = 1.0 - (max(float(item_sims[idx, j]) for j in earlier) if earlier else 0.0)
        novelty = max(0.0, min(1.0, novelty))
        if it["dup_of"]:
            novelty = min(novelty, 0.2)
        # --- credibility / evidence (independent of AI)
        cred = publisher_credibility(src.get("credibility_score") or 0.5, it["publisher"] or "", it["url"] or "", src["type"])
        verification = verification_for(src["type"], it["url"] or "", it, cred)
        evidence = min(1.0, EVIDENCE[verification] + 0.1 * min(2, it["corroborations"] or 0))
        # --- impact / urgency / polarity
        impact = (found["impact"] if part == "doer" else 0.4) * (0.45 + 0.55 * rel)
        threat_n, opp_n = len(THREAT_RX.findall(text)), len(OPP_RX.findall(text))
        urgency = 0.25 + 0.3 * recency + (0.25 if URGENT_RX.search(text) else 0) + (0.1 if topic == "regulation" else 0) \
            + (0.1 if sent < -0.4 else 0)
        urgency = min(1.0, urgency)
        polarity = "threat" if threat_n > opp_n or (sent < -0.35 and threat_n) else "opportunity" if opp_n > threat_n else "neutral"
        polarity = insight.polarity_of(found["event"], about["kind"], part, polarity)
        near = insight.closeness({**it, "relevance": rel}, about["kind"], src["type"])
        review = it["title"].startswith("★")
        chance = importance.probability({"kind": about["kind"], "review": review, "niche": float(near_us[idx, 0]), "words": float(near_us[idx, 1]), "relevance": rel,
                                         "impact": found["impact"], "near": near, "credibility": cred, "corroborations": it["corroborations"]})
        fresh = math.exp(-a / 60) if a is not None else 0.5  # "what matters now": last month counts more than half a year ago
        score = chance * (0.6 + 0.3 * fresh + 0.1 * novelty)
        evergreen = (found["event"] == "guide" or bool(_EVERGREEN.search(it["title"]))) and src["type"] not in ("webpage", "site_updates")
        if evergreen:
            score *= 0.6
        note = (db.loads(it["analysis"], {}) or {}).get("interpretation") or {}
        minor = note.get("material") is False and it["analysed_by"] not in (None, "rule-based", "built-in ML")
        if minor:  # a language model read it and found no effect on this company
            score *= NOT_MATERIAL
        liked, weight, liked_why = taste.get(it["id"], (None, 0.0, ""))
        if liked is not None:  # up to 50 % higher or lower, depending on how many clicks there are to learn from
            score = min(1.0, score * (1 + weight * (2 * liked - 1)))
        enough = rel >= 0.55 if about["kind"] == "internal" else chance >= importance.IMPORTANT  # own files: what fits our topics goes into the report
        significant = int(enough and not it["dup_of"] and not evergreen
                          and insight.matters(found["event"], about["kind"], part, near))
        by_model = it["analysed_by"] not in (None, "rule-based", "built-in ML")  # a language model's own judgement is kept
        why = []
        if liked_why:
            why.append(liked_why)
        if evergreen:
            why.append("a guide or price page, not news")
        if review:
            why.append("one review alone says little; reviews count together in the report")
        why.append(f"{chance:.0%} likely to matter")
        if minor:
            why.append("judged to have no real effect on this company")
        if top1 >= 0.15:
            why.append(f"matches profile facet “{truncate(best_facet, 60)}”")
        if hits_company:
            why.append(f"mentions {company['name']}")
        if hits_comp:
            why.append(f"mentions competitor {', '.join(hits_comp[:2])}")
        if hits_geo:
            why.append(f"concerns {', '.join(hits_geo[:3])}")
        why.append(f"relevance {rel:.2f}")
        why.append(f"{topic.replace('_', ' ')} topic (impact {impact:.2f})")
        why.append(f"{'published ' + str(int(a)) + 'd ago' if a is not None else 'undated'}")
        why.append(f"source reliability {cred:.2f} ({verification.replace('_', ' ')})")
        why.append(f"novelty {novelty:.2f}")
        if it["corroborations"]:
            why.append(f"corroborated by {it['corroborations']} other publisher(s)")
        rows.append((it["id"], {
            "topic": topic, "sentiment": round(sent, 3), "relevance": round(rel, 3), "impact": round(impact, 3),
            "urgency": round(urgency, 3), "credibility": round(cred, 3), "recency": round(recency, 3),
            "novelty": round(novelty, 3), "evidence_strength": round(evidence, 3), "score": round(score, 3),
            "polarity": (it["polarity"] or polarity) if by_model else polarity,
            "verification": verification, "significant": int(bool(it["significant"]) and not review) if by_model else significant,
            "subject": about["kind"], "subject_name": about["name"], "personal": None if liked is None else round(liked, 3),
            "explanation": "; ".join(why)}))
        n += 1
    db.update_many("items", rows)
    step(f"Scored {n} records (relevance, impact, urgency, credibility, recency, novelty)")
    return n


INTERPRET_SYSTEM = """You are the head of strategy at the company described below, triaging this week's intelligence.
Each item has an "about" field that says who it is about. It is always correct. If it is about a COMPETITOR, then the
complaint, praise or news belongs to that competitor and never to our own product: explain what it means for us from outside.
For each item:
- "what_happened": ONLY what the evidence text says (no outside facts). If the snippet is thin, say so.
- "material": true only if it could plausibly change this company's revenue, customers, costs, positioning or compliance;
  false for general news that merely shares keywords.
- "why_it_matters": specific to THIS company - name the affected offering, segment, geography or founder priority. No generic advice.
- "business_area": one of: product, pricing, sales, marketing, partnerships, operations, compliance, customer_success, strategy.
- "polarity": opportunity | threat | neutral.  "urgency": high | medium | low.
- "consider": one concrete thing the company should consider doing (verb first, specific, small enough for this week or month).
- "confidence": 0-1, your confidence in the interpretation (this is NOT evidence that the event is true)."""

INTERPRET_PROMPT = """Company profile (from research + founder interview):
{profile}

Items:
{items}

Return JSON: {{"items": [{{"id": <id>, "what_happened": "...", "material": true, "why_it_matters": "...", "business_area": "...",
"polarity": "...", "urgency": "...", "consider": "...", "confidence": 0.0}}]}}"""

URG = {"high": 0.9, "medium": 0.6, "low": 0.3}


def _float_or_none(v):
    try:
        f = float(v)
        return f if 0 <= f <= 1 else None
    except (TypeError, ValueError):
        return None


def interpret_items(company_id: int, limit: int | None = None, ctx: JobContext | None = None, since: str | None = None) -> int:
    """LLM interpretation for the highest-ranked, not-yet-interpreted items (rule-based fallback)."""
    step = ctx.step if ctx else (lambda m: None)
    p = get_profile(company_id)
    prof = profile_summary_for_prompt(company_id, p, 2600)
    company = db.one("SELECT * FROM companies WHERE id=?", (company_id,))
    comps = {c["id"]: c["name"] for c in db.q("SELECT id, name FROM competitors WHERE company_id=? AND status='approved'",
                                              (company_id,))}
    srcs = {s["id"]: s for s in db.q("SELECT id, type FROM sources WHERE company_id=?", (company_id,))}
    known = f"{prof} {' '.join(comps.values())}"
    limit = limit or config.INTERPRET_LIMIT
    # Lexical relevance is only a coarse pre-filter (headlines are short); the model judges materiality.
    where = "company_id=? AND dup_of IS NULL AND analysed_by IS NULL AND relevance >= 0.15"
    params: list = [company_id]
    if since:
        where += " AND discovered_at >= ?"
        params.append(since)
    cands = db.q(f"SELECT * FROM items WHERE {where} ORDER BY score DESC LIMIT ?", (*params, limit))
    if not cands:
        return 0
    step(f"Interpreting top {len(cands)} signals with {llm.active_provider_label()}")
    done = replaced = 0
    for b in range(0, len(cands), 8):
        batch = cands[b:b + 8]
        about = {i["id"]: subject.detect(i, company, comps, srcs.get(i["source_id"])) for i in batch}
        listing = "\n\n".join(
            f"id={i['id']} | about={_about_label(about[i['id']], company['name'])} | category={i['category']} | topic={i['topic']} | publisher={i['publisher']} | date={i['published_at'] or 'unknown'}\n"
            f"title: {i['title']}\nevidence: {truncate(i['snippet'] or '(headline only)', 420)}" for i in batch)
        data, used = llm.chat_json(INTERPRET_SYSTEM, INTERPRET_PROMPT.format(profile=prof, items=listing),
                                   purpose="interpret", temperature=0.2, max_tokens=3500)
        by_id = {}
        if isinstance(data, dict):
            for d in data.get("items", []):
                try:
                    by_id[int(d.get("id"))] = d
                except (TypeError, ValueError):
                    continue
        for it in batch:
            d = by_id.get(it["id"])
            sub = about[it["id"]]
            if d:
                why_not = _note_problem(d, it, sub, company["name"], known)
                if why_not:  # the model's note is not trustworthy: use the offline note instead, and say why
                    d, replaced = None, replaced + 1
                    analysis = _rule_interpretation(company_id, it, p, sub, company["name"], (srcs.get(it["source_id"]) or {}).get("type", ""))
                    analysis["replaced_ai_note"] = why_not
                    db.update("items", it["id"], {"analysis": analysis, "analysed_by": "built-in ML", "analysed_at": db.now()})
                    done += 1
                    continue
                urg = URG.get(str(d.get("urgency", "")).lower(), it["urgency"] or 0.5)
                material = bool(d.get("material", True))
                analysis = {"evidence": {"title": it["title"], "snippet": it["snippet"], "url": it["url"],
                                         "publisher": it["publisher"], "published_at": it["published_at"]},
                            "interpretation": {k: d.get(k) for k in ("what_happened", "why_it_matters", "business_area",
                                                                    "polarity", "urgency", "consider", "material")},
                            "interpreted_by": used}
                pol = str(d.get("polarity", it["polarity"] or "neutral")).lower()
                if pol not in ("opportunity", "threat", "neutral"):
                    pol = it["polarity"] or "neutral"
                db.update("items", it["id"], {
                    "score": round((it["score"] or 0) * (1 if material else NOT_MATERIAL), 3),
                    "analysis": analysis, "polarity": pol, "urgency": round(0.5 * (it["urgency"] or 0.5) + 0.5 * urg, 3),
                    "ai_confidence": _float_or_none(d.get("confidence")),
                    # material per the analyst AND not off-topic per the independent lexical measure
                    # ... and one app review alone is not news; reviews count together in the report
                    "significant": int(material and (it["relevance"] or 0) >= 0.2 and not it["title"].startswith("★")),
                    "analysed_by": used, "analysed_at": db.now()})
            else:
                db.update("items", it["id"], {"analysis": _rule_interpretation(company_id, it, p, sub, company["name"],
                                                                                       (srcs.get(it["source_id"]) or {}).get("type", "")),
                                              "analysed_by": "built-in ML",
                                              "analysed_at": db.now()})
            done += 1
    step(f"Interpreted {done} signals" + (f"; {replaced} AI note(s) failed the check and were replaced" if replaced else ""))
    return done


def _about_label(sub: dict, us: str) -> str:
    return {"competitor": f"COMPETITOR {sub['name']} (not {us})", "own": f"OUR COMPANY {us}",
            "internal": f"OUR OWN DATA ({us})"}.get(sub["kind"], "the market in general")


def _note_problem(d: dict, it: dict, sub: dict, us: str, known: str) -> str:
    """Why an AI note cannot be shown ('' when it is fine). Checked offline, so it also works when no second model answers."""
    note = f"{d.get('why_it_matters') or ''} {d.get('consider') or ''}"
    if subject.mixed_up(note, sub, us):
        return f"it described a complaint about {sub['name']} as if it were about {us}"
    evidence = f"{it['title']}. {it['snippet'] or ''} {it['publisher'] or ''} {sub['name']}"
    if d.get("what_happened"):
        g = ground.check(str(d["what_happened"]), evidence, known, min_similarity=0.25)
        if not g["ok"]:
            return "; ".join(g["problems"])
    bad = [x for x in ground.check(str(d.get("why_it_matters") or ""), evidence, known, min_similarity=0.0)["problems"]
           if x.startswith("number")]
    return "; ".join(bad)


def _rule_interpretation(company_id: int, it: dict, p: dict, sub: dict | None = None, us: str = "", source_type: str | None = None) -> dict:
    """The offline note, written from the event, who the record is about and how close it is to us (see ml/insight.py)."""
    us = us or p.get("name") or "your company"
    sub = sub or {"kind": it.get("subject") or "market", "name": it.get("subject_name") or "the market"}
    if source_type is None:
        source_type = (db.scalar("SELECT type FROM sources WHERE id=?", (it["source_id"],)) if it.get("source_id") else "") or ""
    found, part = read_event(it, sub, source_type)
    words = set(tokens(f"{it['title']} {it['snippet'] or ''}"))

    def named(phrases: list[str]) -> str:
        """The first phrase that is in the text with all its words; one shared word would prove nothing."""
        return next((x for x in phrases if x and len(set(tokens(x))) >= 2 and set(tokens(x)) <= words), "")
    prio = [v.get("text") for v in (p.get("intelligence", {}).get("growth_priorities") or []) if isinstance(v, dict) and v.get("text")]
    note = insight.write_note(it, sub, us, found, part, insight.closeness(it, sub["kind"], source_type), it["polarity"] or "neutral",
                              it["urgency"] or 0.5, named(p.get("offerings", []) + p.get("category_keywords", [])), named(prio))
    note["material"] = bool(it["significant"])
    return {"evidence": {"title": it["title"], "snippet": it["snippet"], "url": it["url"], "publisher": it["publisher"],
                         "published_at": it["published_at"]},
            "interpretation": note, "interpreted_by": "built-in ML"}


def upgrade_old_records() -> int:
    """Records from the first version do not say who they are about: score them again and replace notes that mixed companies up."""
    fixed = 0
    for c in db.q("SELECT DISTINCT c.id, c.name FROM companies c JOIN items i ON i.company_id=c.id WHERE i.subject IS NULL AND i.score IS NOT NULL"):
        score_items(c["id"])
        p = get_profile(c["id"])
        for it in db.q("SELECT * FROM items WHERE company_id=? AND analysed_by IS NOT NULL AND subject='competitor'", (c["id"],)):
            sub = {"kind": "competitor", "name": it["subject_name"]}
            note = (db.loads(it["analysis"], {}) or {}).get("interpretation") or {}
            if subject.mixed_up(f"{note.get('why_it_matters') or ''} {note.get('consider') or ''}", sub, c["name"]):
                new = _rule_interpretation(c["id"], it, p, sub, c["name"])
                new["replaced_ai_note"] = f"it described a complaint about {sub['name']} as if it were about {c['name']}"
                db.update("items", it["id"], {"analysis": new, "analysed_by": "built-in ML"})
                fixed += 1
    return fixed


def rewrite_notes(company_id: int) -> int:
    """Read every record again with the current rules and write the offline notes again. Notes by a language model stay as they are."""
    score_items(company_id)
    company, p = db.one("SELECT name FROM companies WHERE id=?", (company_id,)), get_profile(company_id)
    types = {s["id"]: s["type"] for s in db.q("SELECT id, type FROM sources WHERE company_id=?", (company_id,))}
    rows = []
    for it in db.q("SELECT * FROM items WHERE company_id=? AND analysed_by IN ('built-in ML', 'rule-based')", (company_id,)):
        note = _rule_interpretation(company_id, it, p, None, company["name"], types.get(it["source_id"], ""))
        kept = (db.loads(it["analysis"], {}) or {}).get("replaced_ai_note")
        rows.append((it["id"], {"analysis": {**note, **({"replaced_ai_note": kept} if kept else {})}, "analysed_by": "built-in ML"}))
    db.update_many("items", rows)
    return len(rows)


def upgrade_notes(seconds: float = 20) -> int:
    """After an update of the rules: bring the saved companies up to date, one by one. What does not fit in the time waits for the next start."""
    start, done = time.monotonic(), 0
    fresh = {r["prompt_hash"] for r in db.q("SELECT prompt_hash FROM llm_cache WHERE provider='notes' AND response=?", (insight.VERSION,))}
    for c in db.q("SELECT id FROM companies ORDER BY id"):
        key = f"notes-{c['id']}"
        if key in fresh:
            continue
        if time.monotonic() - start > seconds:
            break
        rewrite_notes(c["id"])
        db.execute("INSERT INTO llm_cache(prompt_hash, provider, response, created_at) VALUES (?,?,?,?) ON CONFLICT (prompt_hash) "
                   "DO UPDATE SET response=excluded.response", (key, "notes", insight.VERSION, db.now()))
        done += 1
    return done


def analyse(company_id: int, ctx: JobContext | None = None, since: str | None = None) -> None:
    score_items(company_id, ctx=ctx)
    interpret_items(company_id, ctx=ctx, since=since)
