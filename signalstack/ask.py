"""Ask a question about the collected intelligence, and get an answer with links to its sources (RAG).

1. Understand  - which tracked company and which time span does the question mean?
2. Search      - rank records by meaning and by words; keep the time span and company as filters.
3. Answer      - a language model may write the answer from those records only, and every sentence must cite one. Its numbers and
                 names are then checked offline. Without a model, or when the check fails, the best passages are shown as they are.

When nothing fits, the answer is "I don't know from what we collected", never a guess.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

import numpy as np

from . import db, llm
from .ml import ground
from .ml.embed import embed
from .ml.subject import mentions, name_variants
from .textutil import tokens, truncate

TOP = 6
_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]
INTENT = {  # question words -> event type
    "product_launch": r"launch|new product|releas|introduc", "pricing": r"pric|fee|charg|cost|discount", "funding": r"fund|rais|invest|valuation",
    "complaint": r"complain|unhappy|problem|hate|bad review|issues?\b", "regulation": r"rule|regulat|law|legal|policy|ban",
    "people": r"hir|lay.?off|laid off|laying off|job cut|fired|ceo|resign", "partnership": r"partner|tie.?up|collaborat", "acquisition": r"acqui|merge|takeover|bought"}
_SELF = re.compile(r"what (do|does) (we|our company|the company|this company|they|it)\b.{0,12}\bdo\b|what is (our|this) (company|business)|describe (us|our|this)", re.I)
ASK_SYSTEM = """You answer a founder's question using ONLY the numbered records given. Rules:
- Every sentence ends with the record numbers it is based on, like [S12] or [S12][S40].
- Use only numbers, names and dates that appear in those records. Do not add background knowledge.
- Say clearly who each record is about; the "about" field is always right.
- If the records do not answer the question, set "found" to false.
- Plain, short English. At most 5 sentences."""


def time_span(q: str, now: datetime | None = None) -> tuple[str, str, str] | None:
    """-> (from, to, label) for phrases such as "last week", "this month", "in November"."""
    now = now or datetime.now(timezone.utc)
    low, day = q.lower(), now.replace(hour=0, minute=0, second=0, microsecond=0)
    far = (now + timedelta(days=1)).isoformat()
    if m := re.search(r"(?:last|past)\s+(\d{1,3})\s+(day|week|month)s?", low):
        n = int(m[1]) * {"day": 1, "week": 7, "month": 30}[m[2]]
        return (now - timedelta(days=n)).isoformat(), far, f"the last {m[1]} {m[2]}s"
    if "yesterday" in low:
        return (day - timedelta(days=1)).isoformat(), day.isoformat(), "yesterday"
    if "today" in low:
        return day.isoformat(), far, "today"
    if "this week" in low or "past week" in low or "last week" in low or "recent" in low:
        n = 14 if "last week" in low or "recent" in low else 7
        return (now - timedelta(days=n)).isoformat(), far, "the last two weeks" if n == 14 else "the last 7 days"
    if "this month" in low:
        return day.replace(day=1).isoformat(), far, "this month"
    if "last month" in low:
        end = day.replace(day=1)
        return (end - timedelta(days=1)).replace(day=1).isoformat(), end.isoformat(), "last month"
    for n, name in enumerate(_MONTHS, 1):
        if re.search(rf"\b(in|during|since) {name}\b", low):
            y = now.year if n <= now.month else now.year - 1
            start = datetime(y, n, 1, tzinfo=timezone.utc)
            end = datetime(y + (n == 12), n % 12 + 1, 1, tzinfo=timezone.utc)
            return start.isoformat(), far if "since" in low else end.isoformat(), f"{name.title()} {y}"
    return None


def search(company_id: int, question: str, n: int = TOP) -> dict:
    company = db.one("SELECT * FROM companies WHERE id=?", (company_id,))
    comps = [c["name"] for c in db.q("SELECT name FROM competitors WHERE company_id=? AND status='approved'", (company_id,))]
    about = [c for c in comps if mentions(question, name_variants(c))]
    ours = bool(mentions(question, name_variants(company["name"], company["domain"]))) or \
        bool(re.search(r"\b(us|we|our|my|me)\b", question, re.I)) and not about
    span = time_span(question)
    rows = db.q("SELECT id, title, snippet, url, publisher, published_at, discovered_at, topic, subject, subject_name, score, verification, "
                "polarity FROM items WHERE company_id=? AND dup_of IS NULL", (company_id,))
    docs = [{"ref": f"S{r['id']}", "title": r["title"], "text": r["snippet"] or "", "url": r["url"], "publisher": r["publisher"],
             "date": (r["published_at"] or "")[:10], "about": r["subject_name"] or "the market", "kind": "record", "row": r} for r in rows]
    if span:
        docs = [d for d in docs if span[0] <= (d["row"]["published_at"] or d["row"]["discovered_at"]) < span[1]]
    if about:
        named = [d for d in docs if d["about"] in about or any(mentions(d["title"] + " " + d["text"], name_variants(a)) for a in about)]
        docs = named
    if not span and not about:  # questions such as "what do we do?" are answered from the company's own pages
        for f in db.q("SELECT id, statement, source_url, kind FROM facts WHERE company_id=?", (company_id,)):
            docs.append({"ref": f"F{f['id']}", "title": f["statement"], "text": "", "url": f["source_url"], "publisher": "company profile",
                         "date": "", "about": company["name"], "kind": "fact" if f["kind"] == "fact" else "assumption", "row": {}})
    scope = {"about": about, "span": span[2] if span else "", "searched": len(docs)}
    if not docs:
        return {"hits": [], **scope}
    if _SELF.search(question) and not about:
        facts = [d for d in docs if d["ref"].startswith("F")]
        if facts:
            order = np.argsort(-(embed([d["title"] for d in facts]) @ embed(["what the company does, its products, services and customers"])[0]))
            return {"hits": [{**facts[i], "match": 1.0} for i in order[:4]], **scope}
    texts = [f"{d['title']}. {d['text'][:300]}" for d in docs]
    meaning = embed(texts) @ embed([question])[0]
    ignore = {t for a in [*about, company["name"]] for t in tokens(a)}
    qt = {t for t in tokens(question)} - ignore
    df = {t: sum(t in x.lower() for x in texts) for t in qt}
    words = np.array([sum(np.log(1 + len(texts) / (1 + df[t])) for t in qt if t[:6] in x.lower()) for x in texts])
    words = words / max(words.max(), 1e-6)
    want = [t for t, rx in INTENT.items() if re.search(rf"\b(?:{rx})", question, re.I)]
    bonus = np.array([0.18 if d["row"].get("topic") in want or ("complaint" in want and d["title"][:2] in ("★1", "★2")) else 0 for d in docs])
    if ours:
        bonus = bonus + np.array([0.08 if d["about"] == company["name"] else 0 for d in docs])
    s = meaning + 0.25 * words + bonus + np.array([0.08 * (d["row"].get("score") or 0) for d in docs])
    # A record counts as an answer when it is close in meaning, or when the company and the kind of event both match.
    fits = (meaning >= 0.42) | ((bonus >= 0.18) & (meaning >= (0.12 if about else 0.2))) | (bool(about) & (not want) & (len(qt) <= 1))
    order = [i for i in np.argsort(-s) if fits[i]][:n]
    return {"hits": [{**docs[i], "match": round(float(s[i]), 3)} for i in order], **scope}


def _nothing(found: dict) -> str:
    where = f" about {', '.join(found['about'])}" if found["about"] else ""
    when = f" from {found['span']}" if found["span"] else ""
    return f"I don't know from what we have collected. I looked through {found['searched']} records{where}{when} and none of them answers this."


def _passages(hits: list[dict]) -> str:
    return "\n".join(f"- {h['title']}" + (f": {truncate(h['text'], 200)}" if h["text"] and h["title"].startswith("★") else "") + f" [{h['ref']}]"
                     for h in hits[:4])


def answer(company_id: int, question: str, use_llm: bool = True) -> dict:
    question = question.strip()[:400]
    found = search(company_id, question)
    hits, by = found["hits"], "search"
    text = ""
    if hits and use_llm:
        llm.patience.set(6.0)
        listing = "\n".join(f"[{h['ref']}] about={h['about']} | {h['date'] or 'undated'} | {h['publisher']} | {h['title']} — {truncate(h['text'], 420)}"
                            for h in hits)
        data, used = llm.chat_json(ASK_SYSTEM, f"Question: {question}\n\nRecords:\n{listing}\n\n"
                                   'Return JSON: {"found": true, "sentences": ["sentence [S1]", "..."]}', purpose="ask", temperature=0.1, max_tokens=900)
        if isinstance(data, dict) and data.get("found") is False:
            hits = []
        elif isinstance(data, dict):
            by_ref, good = {h["ref"]: h for h in hits}, []
            for sent in data.get("sentences") or []:
                refs = [r for r in re.findall(r"[SF]\d+", str(sent)) if r in by_ref]
                evidence = " ".join(f"{by_ref[r]['title']}. {by_ref[r]['text']} {by_ref[r]['about']} {by_ref[r]['publisher']} {by_ref[r]['date']}" for r in refs)
                claim = re.sub(r"\s*\[[SF]\d+(?:,\s*[SF]\d+)*\]", "", str(sent))
                if refs and ground.check(claim, evidence, question)["ok"]:
                    good.append(claim.strip() + " " + "".join(f"[{r}]" for r in dict.fromkeys(refs)))
            if good:
                text, by = " ".join(good), used
    ok = bool(hits)
    if ok and not text:
        text = _passages(hits)
    refs = set(re.findall(r"[SF]\d+", text))
    sources = [{k: h[k] for k in ("ref", "title", "url", "publisher", "date", "about", "kind")} for h in hits if h["ref"] in refs or by != "search"]
    out = {"found": ok, "text": text if ok else _nothing(found), "sources": sources if ok else [], "by": by if ok else "search",
           "about": found["about"], "span": found["span"], "searched": found["searched"]}
    db.insert("questions", {"company_id": company_id, "question": question, "answer": out, "answered_by": out["by"], "created_at": db.now()})
    return out


def suggestions(company_id: int) -> list[str]:
    comps = [c["subject_name"] for c in db.q("SELECT subject_name, COUNT(*) n FROM items WHERE company_id=? AND subject='competitor' GROUP BY "
                                             "subject_name ORDER BY n DESC LIMIT 3", (company_id,)) if c["subject_name"]]
    out = [f"What did {comps[0]} launch recently?", f"What do customers complain about with {comps[-1]}?"] if comps else []
    return out + ["What rules are changing in our market?", "Who raised funding?"]
