"""Offline fact check: is a statement supported by the evidence it cites?

It needs no language model. Every number and every name in the statement must appear in the cited evidence (or in the
company's own profile), and the statement has to be about the same thing as the evidence.
"""
from __future__ import annotations

import re

from .embed import _pieces, similarity

_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
_NAME = re.compile(r"\b(?:[A-Z][a-zA-Z0-9&’'\-]*[a-z0-9]|[A-Z]{2,}[a-z0-9]*)\b")
_WORDS = re.compile(r"[a-z0-9]+")
# Capitalised words that are ordinary English, roles or labels rather than names.
COMMON = set("""the this that these those a an and or but if in on at to for from of with without by as is are was were be been it its we our us
they their you your he she new no not only more most less may might could should would can will also after before during while when where who
what why how which there here all any some each every both either neither one two three four five first second third next last now today week
month year monday tuesday wednesday thursday friday saturday sunday january february march april may june july august september october
november december q1 q2 q3 q4 fy india indian global company companies customers customer users user market markets industry competitor
competitors competition review reviews app apps ai api ui ux ceo cto cfo coo founder head team product pricing growth marketing sales legal
operations compliance strategy finance support partnerships threat opportunity risk evidence impact report reports news launch launches
create build run prepare publish add offer update compare track monitor assess check launch review analyse analyze draft highlight consider
develop introduce expand improve reduce increase leverage potential recent rising growing strong weak high low medium early possible
synthetic test data direct user feedback b2b b2c saas faq seo roi kpi crm ios android iphone ipad""".split())


def _norm_num(n: str) -> str:
    return n.replace(",", "").rstrip(".").lstrip("0") or "0"


def numbers(text: str) -> set[str]:
    return {_norm_num(n) for n in _NUM.findall(re.sub(r"\bS\d+\b", " ", text or ""))}


def names(text: str) -> set[str]:
    out = set()
    for m in _NAME.finditer(re.sub(r"\bS\d+\b", " ", text or "")):
        w = re.sub(r"['’]s$", "", m.group(0))
        before = (text or "")[:m.start()].rstrip()
        starts_sentence = not before or before[-1] in ".!?:;—–-•\"“(\n"
        if w.lower() in COMMON:
            continue
        # "Hiring slows down": an ordinary word that is only capitalised because it opens the sentence. Unusual words
        # ("Blinkit") are not in the vocabulary as one piece, so they still count as names.
        if starts_sentence and w[1:].islower() and len(_pieces(w.lower())) == 1:
            continue
        out.add(w.lower())
    return out


def check(claim: str, evidence: str, known: str = "", min_similarity: float = 0.18) -> dict:
    """-> {"ok": bool, "problems": [plain-English reasons], "similarity": float}"""
    ev_num, kn_num = numbers(evidence), numbers(known)
    problems = []
    # Single digits are usually list positions or "2 weeks" in an action, not a claimed fact.
    bad = sorted(n for n in numbers(claim) - ev_num - kn_num if len(n.replace(".", "")) > 1)
    if bad:
        problems.append("number not in the source: " + ", ".join(bad[:4]))
    pool = set(_WORDS.findall((evidence + " " + known).lower()))
    joined = "".join(_WORDS.findall((evidence + " " + known).lower()))
    missing = [n for n in names(claim) if not all(w in pool or (len(w) > 3 and w in joined) for w in _WORDS.findall(n))]
    if missing:
        problems.append("name not in the source: " + ", ".join(sorted(missing)[:4]))
    sim = float(similarity([claim], [evidence])[0, 0]) if claim and evidence else 0.0
    if sim < min_similarity:
        problems.append("the statement is about something else")
    return {"ok": not problems, "problems": problems, "similarity": round(sim, 3)}
