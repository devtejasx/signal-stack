"""Tests for the offline models, the new pages and who may do what. No network and no AI service is used."""
import json
import re
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from signalstack import analysis, ask, auth, brief, changes, config, db, fetch, pipeline
from signalstack.ml import company_kb, ground, industry, learn, profile_builder, stories, subject
from signalstack.web import app

ZERODHA, LICIOUS = 2, 3


@pytest.fixture(scope="module")
def site():
    with TestClient(app, follow_redirects=False) as c:
        yield c


def client():
    return TestClient(app, follow_redirects=False)


def own_company(c, name="Test Shop", domain=None):
    """A company that belongs to this visitor, made without the network."""
    c.get("/")
    v = auth.visitor(c.cookies.get(auth.COOKIE))
    domain = domain or f"shop-{abs(hash(v.owner)) % 10 ** 9}.test"
    return pipeline.create_company(name, domain, v.owner), v


# ------------------------------------------------------------------ who is it about
GROWW = {"competitor_id": 7, "category": "customers", "publisher": "App Store review (Groww Stocks)", "title": "★1 — App is very unintuitive",
         "snippet": "Keep things simple."}


def test_review_of_a_competitor_is_about_the_competitor():
    s = subject.detect(GROWW, {"name": "Zerodha", "domain": "zerodha.com"}, {7: "Groww"}, {"type": "appstore_reviews"})
    assert (s["kind"], s["name"]) == ("competitor", "Groww")


@pytest.mark.parametrize("note,wrong", [
    ("Direct customer feedback on Zerodha’s UI could affect trader satisfaction.", True),
    ("Complaints about Zerodha's app may increase churn.", True),
    ("Customers dislike Groww's app, which Zerodha can use in its marketing.", False),
    ("The complaint points to a gap in a rival platform.", False)])
def test_mixed_up_notes_are_caught(note, wrong):
    assert subject.mixed_up(note, {"kind": "competitor", "name": "Groww"}, "Zerodha") is wrong


def test_mixed_up_ai_note_is_replaced(monkeypatch):
    analysis.upgrade_old_records()
    it = db.one("SELECT * FROM items WHERE company_id=? AND subject='competitor' AND publisher LIKE 'App Store%' ORDER BY id LIMIT 1", (ZERODHA,))
    db.execute("UPDATE items SET analysed_by='x' WHERE company_id=? AND id!=?", (ZERODHA, it["id"]))
    db.update("items", it["id"], {"analysed_by": None, "relevance": 0.9, "score": 0.9})
    seen = {}

    def fake(system, user, **k):
        seen["prompt"] = user
        return {"items": [{"id": it["id"], "what_happened": it["title"], "material": True, "polarity": "threat", "urgency": "high",
                           "why_it_matters": "Direct customer feedback on Zerodha's UI could hurt retention.", "consider": "Fix the UI."}]}, "fake:model"
    monkeypatch.setattr(analysis.llm, "chat_json", fake)
    assert analysis.interpret_items(ZERODHA) == 1
    new = db.one("SELECT * FROM items WHERE id=?", (it["id"],))
    a = db.loads(new["analysis"])
    assert "about=COMPETITOR Groww (not Zerodha)" in seen["prompt"]
    assert new["analysed_by"] == "built-in ML" and "as if it were about Zerodha" in a["replaced_ai_note"]
    assert "unhappy with Groww" in a["interpretation"]["why_it_matters"]


# ------------------------------------------------------------------ fact check and stories
EVIDENCE = "Swiggy Instamart layoffs: Quick commerce company to fire 340 employees"


@pytest.mark.parametrize("claim,ok", [("Swiggy Instamart is cutting 340 jobs", True), ("Swiggy Instamart is cutting 900 jobs", False),
                                      ("Blinkit is cutting 340 jobs", False), ("SEBI will tighten derivatives rules", False)])
def test_offline_fact_check(claim, ok):
    assert ground.check(claim, EVIDENCE)["ok"] is ok


def test_brief_drops_a_claim_the_second_model_skipped(monkeypatch):
    by = {"S1": {"title": EVIDENCE, "snippet": "", "publisher": "Mint"}}
    syn = {k: [] for k in brief._CLAIM_TEXT}
    syn["risks"] = [{"title": "Swiggy cuts 900 jobs", "impact": "Less competition", "signal_ids": ["S1"]},
                    {"title": "Swiggy Instamart cuts 340 employees", "impact": "It may slow down", "signal_ids": ["S1"]}]
    monkeypatch.setattr(brief.llm, "chat_json", lambda *a, **k: (None, "none"))
    g = brief._grounding_check(syn, by)
    assert g["removed"] == 1 and [x["title"] for x in syn["risks"]] == ["Swiggy Instamart cuts 340 employees"]


def test_section_summary_may_not_blame_us_for_a_competitors_reviews():
    by = {"S335": {"subject": "competitor", "subject_name": "Groww"}, "S9": {"subject": "own", "subject_name": "Zerodha"}}
    syn = {"customer_summary": "Users praise the flat fee but criticize UI complexity that can mis-click F&O features (S335). "
                               "Groww users complain about support (S335). Our users complain about outages (S9)."}
    brief._check_summaries(syn, by, "Zerodha")
    assert syn["customer_summary"] == "Groww users complain about support (S335). Our users complain about outages (S9)."


def test_same_story_in_other_words_is_joined():
    day = "2026-11-20T08:00:00+00:00"
    idx = stories.StoryIndex([{"id": 1, "title": EVIDENCE, "published_at": day, "discovered_at": day}])
    def find(title, d=day):
        return idx.find({"title": title, "published_at": d, "discovered_at": d})
    assert find("Swiggy's Instamart to cut 340 jobs amid AI push")["id"] == 1
    assert find("Swiggy's Instamart to cut 900 jobs amid AI push") is None
    assert find("Swiggy's Instamart to cut 340 jobs amid AI push", "2026-12-20T08:00:00+00:00") is None
    assert find("Zepto raises 340 million dollars from investors") is None


# ------------------------------------------------------------------ models
@pytest.mark.parametrize("text,key", [
    ("Open a free demat account and trade stocks, futures and mutual funds with low brokerage", "investing"),
    ("Order food online from restaurants near you. Fast food delivery at your doorstep", "restaurants"),
    ("Hospital with experienced doctors, surgery, emergency care and patient appointments", "healthcare"),
    ("We make commercial vehicles, cars and electric SUVs. Find a dealer and book a test drive", "automotive")])
def test_industry_model_on_clear_texts(text, key):
    assert key in [k for k, _ in industry.predict([text])[0][:2]]


def test_a_profile_is_built_even_from_a_name_only():
    p = profile_builder.build("Zxqv Paper Mills", "https://zxqv.example/", "zxqv.example")
    assert p["industry"] and p["summary_source"] == "guess" and p["market_topics"] and p["category_keywords"]


def test_company_list_works_offline():
    assert company_kb.size() > 20_000
    assert company_kb.find("", "zerodha.com")["name"] == "Zerodha"
    assert company_kb.find("Zerodha", "some-other-site.com") is None
    alike = company_kb.look_alikes("online stock broker, trade shares and mutual funds", [("investing", 0.9)], ["India"], 8, {"zerodha.com"})
    assert len(alike) >= 5 and all(a["domain"] != "zerodha.com" for a in alike)


def test_useful_clicks_move_similar_news_up():
    cid = LICIOUS
    rows = db.q("SELECT * FROM items WHERE company_id=? ORDER BY id", (cid,))
    texts = [r["title"] for r in rows]
    layoffs = [r for r in rows if "340" in r["title"]]
    assert learn.predict(cid, rows, texts) == {}
    for r in layoffs[:3]:
        db.insert("feedback", {"company_id": cid, "item_id": r["id"], "value": 1, "created_at": db.now()})
    out = learn.predict(cid, rows, texts)
    others = [out[r["id"]][0] for r in rows if "340" not in r["title"]]
    assert out[layoffs[5]["id"]][0] > sorted(others)[int(len(others) * 0.9)]
    assert out[layoffs[5]["id"]][1] <= learn.MAX_WEIGHT
    db.execute("DELETE FROM feedback WHERE company_id=?", (cid,))


# ------------------------------------------------------------------ what changed, questions
@pytest.mark.parametrize("now,of_now,before,of_before,verdict", [
    (20, 40, 4, 40, "up"), (4, 40, 20, 40, "down"), (12, 100, 2, 10, "same"), (2, 20, 1, 20, "same"), (30, 100, 3, 10, "same")])
def test_only_clear_changes_are_reported(now, of_now, before, of_before, verdict):
    assert changes._verdict(now, of_now, before, of_before) == verdict


def test_more_articles_alone_is_not_a_change():
    c = changes.weekly(ZERODHA)
    assert c["ready"] and all(x["now"] is None or x["of_before"] >= 15 for x in c["lines"])


@pytest.mark.parametrize("cid,question", [(ZERODHA, "What is the recipe for biryani?"), (ZERODHA, "Who won the cricket world cup?"),
                                          (LICIOUS, "How do I learn guitar?"), (1, "What is the capital of France?")])
def test_unknown_questions_are_not_answered(cid, question):
    a = ask.answer(cid, question)
    assert not a["found"] and "don't know" in a["text"] and not a["sources"]


def test_questions_are_answered_with_sources():
    a = ask.answer(ZERODHA, "What do customers complain about with Groww?")
    assert a["found"] and a["about"] == ["Groww"] and all(s["about"] == "Groww" and s["url"] for s in a["sources"])


def test_invented_ai_answers_are_not_shown(monkeypatch):
    monkeypatch.setattr(ask.llm, "chat_json", lambda *a, **k: ({"found": True, "sentences": ["Upstox raised 9,999 crore [S321]."]}, "fake"))
    a = ask.answer(ZERODHA, "What did Upstox launch?")
    assert a["found"] and "9,999" not in a["text"] and a["by"] == "search"


def test_time_words():
    now = datetime(2026, 12, 26, 10, tzinfo=timezone.utc)
    assert ask.time_span("What happened this month?", now)[0].startswith("2026-12-01")
    assert ask.time_span("news in November", now)[:2] == ("2026-11-01T00:00:00+00:00", "2026-12-01T00:00:00+00:00")
    assert ask.time_span("news in December 2025?", now) is not None and ask.time_span("Who are our competitors?", now) is None


# ------------------------------------------------------------------ pages and access
PAGES = ["", "/feed", "/feed?about=competitor&days=365&significant=1&q=app", "/stack", "/changes", "/ask", "/briefs", "/profile", "/more", "/sources",
         "/audits", "/runs", "/settings", "/interview"]


@pytest.mark.parametrize("cid", [1, 2, 3])
def test_every_page_opens(site, cid):
    for p in PAGES:
        r = site.get(f"/c/{cid}{p}")
        assert r.status_code == 200, (p, r.status_code, r.text[-300:])
        assert "Traceback" not in r.text and "None</" not in r.text
    b = db.scalar("SELECT MAX(id) FROM briefs WHERE company_id=?", (cid,))
    i = db.scalar("SELECT MAX(id) FROM items WHERE company_id=? AND analysed_by IS NOT NULL", (cid,))
    s = db.scalar("SELECT MAX(id) FROM sources WHERE company_id=?", (cid,))
    for p in (f"/briefs/{b}", f"/briefs/{b}/export.md", f"/briefs/{b}/export.html", f"/items/{i}", f"/sources/{s}"):
        assert site.get(f"/c/{cid}{p}").status_code == 200, p
    for p in ("/", "/accuracy", "/account", "/account?new=1", "/health"):
        assert site.get(p).status_code == 200, p


def test_companies_are_private(site):
    a, b = client(), client()
    cid, _ = own_company(a)
    assert a.get(f"/c/{cid}/more").status_code == 200
    for method, path in (("get", f"/c/{cid}"), ("get", f"/c/{cid}/feed"), ("get", f"/api/c/{cid}/scan"), ("post", f"/c/{cid}/delete"),
                         ("post", f"/api/c/{cid}/scan"), ("post", f"/c/{cid}/ask")):
        assert getattr(b, method)(path).status_code == 404, path
    assert f'/c/{cid}"' not in b.get("/").text and f'/c/{cid}"' in a.get("/").text
    assert a.post(f"/c/{cid}/delete").status_code == 303 and a.get(f"/c/{cid}/more").status_code == 404


def test_demo_companies_cannot_be_changed_online(site, monkeypatch):
    monkeypatch.setattr(config, "DEMO_READ_ONLY", True)
    c = client()
    assert c.post(f"/c/{ZERODHA}/profile", data={"summary": "hacked"}).status_code == 403
    assert c.post(f"/api/c/{ZERODHA}/items/335/feedback", data={"value": 1}).status_code == 403
    assert c.post(f"/c/{ZERODHA}/delete").status_code == 403
    assert c.post(f"/c/{ZERODHA}/ask", data={"question": "What did Upstox launch?"}).status_code == 303


def test_signing_up_keeps_the_guests_companies(site):
    c, secret = client(), "a-long-test-passphrase"
    cid, guest = own_company(c)
    email = f"p{cid}@example.test"
    assert "at least 8" in c.post("/account", data={"email": email, "password": "short", "new": 1}).text
    assert c.post("/account", data={"email": email, "password": secret, "new": 1, "next": f"/c/{cid}/more"}).headers["location"] == f"/c/{cid}/more"
    assert c.get(f"/c/{cid}/more").status_code == 200
    d = client()
    assert "not right" in d.post("/account", data={"email": email, "password": "wrong-password"}).text
    assert d.get(f"/c/{cid}/more").status_code == 404
    d.post("/account", data={"email": email.upper(), "password": secret})
    assert d.get(f"/c/{cid}/more").status_code == 200
    d.post("/logout")
    assert d.get(f"/c/{cid}/more").status_code == 404
    assert secret not in db.one("SELECT password FROM users WHERE email=?", (email,))["password"]


def test_forged_cookies_and_open_redirects(site):
    good = auth.sign("u:1")
    assert auth.visitor(good[:-6] + "AAAAA=").owner.startswith("g:")
    from signalstack.web import _safe_next
    assert [_safe_next(x) for x in ("//evil.test", "https://evil.test", "/\\evil.test", "/c/2/feed")] == ["/", "/", "/", "/c/2/feed"]


def test_too_many_wrong_passwords(site):
    for _ in range(8):
        auth.log_in("nobody@example.test", "x" * 9, "g:x")
    assert "15 minutes" in auth.log_in("nobody@example.test", "x" * 9, "g:x")[1]


def test_guest_limit_online(site, monkeypatch):
    monkeypatch.setattr(config, "LIMITS", True)
    v = auth.Visitor("g:limit-test")
    for _ in range(3):
        assert auth.scan_limit(v, "1.2.3.4") == ""
        auth.count_scan(v, "1.2.3.4")
    assert "free account" in auth.scan_limit(v, "1.2.3.4")


def test_feedback_button(site):
    r = site.post(f"/api/c/{ZERODHA}/items/335/feedback", data={"value": 1})
    assert r.status_code == 200 and r.json()["value"] == 1
    assert "you marked this as useful" in db.one("SELECT explanation FROM items WHERE id=335")["explanation"]
    assert site.post(f"/api/c/{ZERODHA}/items/335/feedback", data={"value": 0}).json()["clicks"] == 0
    assert site.post(f"/api/c/{ZERODHA}/items/335/feedback", data={"value": 5}).status_code == 400
    assert site.post(f"/api/c/{LICIOUS}/items/335/feedback", data={"value": 1}).status_code == 400  # another company's item


# ------------------------------------------------------------------ input and safety
@pytest.mark.parametrize("name,website,result", [
    ("", "zerodha.com", ("Zerodha", "https://zerodha.com/")), ("https://www.zerodha.com/about", "", ("Www.Zerodha", None)),
    ("My Shop", "HTTPS://my-shop.test/x?y=1", ("My Shop", "https://my-shop.test/"))])
def test_typed_input_is_understood(name, website, result):
    n, w = pipeline.clean_input(name, website)
    assert w == result[1] or result[1] is None and "zerodha.com" in w


@pytest.mark.parametrize("name,website", [("", ""), ("Shop", "not a website"), ("x", "http://127.0.0.1:80/"), ("x", "http://localhost/"), ("x", "http://[::1]/")])
def test_bad_input_gets_a_helpful_message(site, name, website):
    with pytest.raises(pipeline.BadInput):
        pipeline.clean_input(name, website)
    r = site.post("/companies", data={"name": name, "website": website})
    assert r.status_code == 303 and r.headers["location"].startswith("/?problem=")


@pytest.mark.parametrize("url", ["http://127.0.0.1/", "http://localhost:8000/", "http://169.254.169.254/latest", "http://10.0.0.5/", "http://[::1]/"])
def test_private_addresses_are_never_read(url):
    r = fetch.Fetcher().get(url, check_robots=False, tries=1)
    assert not r.ok and "private" in r.error


def test_user_text_is_escaped(site):
    c = client()
    cid, _ = own_company(c, name="<script>alert(1)</script>")
    assert "<script>alert(1)" not in c.get(f"/c/{cid}/more").text
    c.post(f"/c/{cid}/ask", data={"question": "<img src=x onerror=alert(1)>"})
    assert "<img src=x" not in c.get(f"/c/{cid}/ask").text


def test_dates_compare_the_same_way():
    assert db.ago(1) < db.now() and re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00", db.ago(0))
    assert datetime.now(timezone.utc) - datetime.fromisoformat(db.ago(7)) < timedelta(days=7, minutes=1)


def test_no_internet_is_noticed_quickly(monkeypatch):
    import httpx
    f, calls = fetch.Fetcher(), []

    def fail(url, **k):
        calls.append(url)
        raise httpx.ConnectError("getaddrinfo failed")
    monkeypatch.setattr(f.client, "get", fail)
    for n in range(12):
        assert not f.get(f"https://site{n}.test/", check_robots=False, tries=1).ok
    assert len(calls) == 4


def test_full_scan_without_internet_still_gives_a_result(monkeypatch):
    import httpx

    from signalstack.jobs import run_job
    f = fetch.Fetcher()
    monkeypatch.setattr(f.client, "get", lambda *a, **k: (_ for _ in ()).throw(httpx.ConnectError("getaddrinfo failed")))
    monkeypatch.setattr(fetch, "_fetcher", f)
    cid = pipeline.create_company("Infosys", "infosys.com", "g:offline")
    for n in range(4):
        j = run_job(cid, "scan", "manual", pipeline.scan_step_job(cid, n))
        assert j["status"] == "success", j["error"]
    from signalstack.profile import get_profile
    p = get_profile(cid)
    assert p["industry_key"] == "it_services" and p["niche"] and p["coverage"]["level"] == "partial" and pipeline.scan_position(cid) == 4


def test_ai_marks_are_never_shown_as_a_persons(site):
    from signalstack import evaluate
    ids = {r["id"] for r in evaluate.sample()}
    marks = json.loads(evaluate.AI_MARKS.read_text(encoding="utf-8"))["marks"]
    assert set(marks) == ids and len(ids) == 100
    db.execute("DELETE FROM labels")
    page = site.get("/accuracy").text
    assert "First check by an AI assistant" in page and "Checked by a person" not in page
    assert "The harder test: 5 companies it had never seen" in page and "An AI marked them, not a person" in page
    fresh = evaluate.new_items()
    assert fresh["now"]["note"] > fresh["before"]["note"] and fresh["n"] == 82
    for i in sorted(ids)[:20]:
        db.insert("labels", {"sample_id": i, "subject": "market", "important": 0, "supported": 1, "created_at": db.now()})
    page = site.get("/accuracy").text
    assert "Checked by a person (20 items)" in page and "AI assistant" not in page
    db.execute("DELETE FROM labels")
