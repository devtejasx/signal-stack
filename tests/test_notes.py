"""The explanations: the right event, the right company in the right part, and nothing claimed that the record does not say."""
import pytest

from signalstack import analysis, brief, db, discovery
from signalstack.ml import events, insight, subject


@pytest.mark.parametrize("title,event", [
    # each of these was explained wrongly by the first version
    ("Swiggy Instamart layoffs: Quick commerce company to fire 340 employees, here is why", "layoffs"),
    ("Swiggy's Instamart plans 340 layoffs as it steps up AI adoption: report", "layoffs"),
    ("FTH Daily suspends Bengaluru operations", "shutdown"),
    ("Zepto tests investor appetite at $3-billion IPO valuation, nearly half its peak", "ipo"),
    ("Dhan launches SIF investing, offering long-short strategies at ₹10 lakh entry point", "launch"),
    ("IDP Education (ASX:IEL) rejects Blackstone’s A$3 bid as too opportunistic", "takeover"),
    ("UK Student Visa Grants to Indians Fall 29%; Refusal Rate Hits 10-Year High", "demand_down"),
    ("FSSAI mandates standardised blue-and-white logo for milk and milk products from July 2028", "rule"),
    ("HDFC Life is AMSEC's top insurance pick with ₹720 target; regulatory risks largely priced in", "shares"),
    ("Top 10 Best Delivery Management Software in India in 2027", "guide"),
    ("5paisa Capital Q2FY27 Income Up 12% To ₹86.5 Crore", "results_up"),
    ("Delhivery Q1FY27 result: Profit falls 65% to ₹32 crore, revenue up 28%", "results"),
    ("Groww crosses 5 crore demat accounts to become first investment platform in India", "results_up"),
    ("Microsoft Cloud Services Will Cost More in India From 2027", "price_up"),
    ("Myntra gets court relief in Rs 4454 cr foreign investment case: Report", "penalty"),
    ("Quick Commerce in India: Missing the Forest for the Dark Stores", "opinion"),
    ("PB Fintech’s PB Pay goes live as RBI-licensed payment aggregator", "launch"),
    ("RBI Authorises RNFI Services As Physical Payment Aggregator", "approval"),
    ("World Bank sees food prices staying high through 2027, with grains leading the rise", "price_up"),
    ("Memory Chip Crunch Set To Pressure India’s Electronics Industry In 2027", "shortage"),
    ("RBI MPC Meet December 2026: Repo Rate Decision Tomorrow", "rates"),
    ("RBI digital payment rules 2027: What changes for UPI, cards, and merchant fees", "rule"),
    # words that only look like an event
    ("31% ROCE, 31% off its high. This smallcap wants to make what India’s steel mills import", "plans"),
    ("Unacademy’s Gaurav Munjal moves to Exec Chairman role; Akhilendra Kumar takes over as CEO", "leadership"),
    ("'We thought we might have to shut down the app': Zepto co-founder recalls technical crisis", "interview"),
    ("3 top Australian universities face revenue losses as visa rejections soar", "results_down"),
    ("UK raises student visa financial requirement from November 30", "rule"),
    ("BSE shares gain over 2% after HDFC Securities raises target price", "shares"),
])
def test_event_of_a_headline(title, event):
    assert events.detect(title)["event"] == event


def test_the_headline_decides_before_the_text():
    found = events.detect("Amit Nanda appointed CEO of bigbasket", "The company launched in 2011 and raised $200 million. Prices and fees rose.")
    assert (found["event"], found["where"]) == ("leadership", "headline")
    assert events.detect("Trouble in Bengaluru", "FreshToHome has suspended its delivery services in the city.")["event"] == "shutdown"
    assert events.detect("A quiet week", "")["event"] == "other"


@pytest.mark.parametrize("title,name,part", [
    ("‘GTA 6 Is Now Live On Blinkit’: CEO Announces Delivery In 11 Indian Cities", "Blinkit", "place"),
    ("Coca-Cola launches zero-caffeine Coke in India, rolls out on Zepto", "Zepto", "place"),
    ("WeWork India share price jumps 40% in 6 months; ICICI Direct sees 37% more gains ahead", "ICICI Direct", "voice"),
    ("Rs 11 Lakh fine on Blinkit, licences suspended for Zepto", "Blinkit", "doer"),
    ("Amit Nanda appointed CEO of bigbasket", "BigBasket", "doer"),
    ("Motherhood Hospitals enters Kerala; acquires Matria Hospital in Kozhikode", "Motherhood Hospitals", "buyer"),
    ("IDP Education rejects Blackstone’s $564.5 million takeover bid", "IDP Education", "doer"),
    ("Ionic Wealth raises Rs 177 crore from Angel One", "Angel One", "named")])
def test_part_a_company_plays(title, name, part):
    assert events.role(title, "", [name], events.detect(title)) == part


@pytest.mark.parametrize("title,text,event,theme", [
    ("★1 — Frequent bugs", "App freezes way too often.", "complaint", "app problems"),
    ("★5 — Best App", "", "praise", ""),
    ("★4 — redesign", "please redesign app for ipad mini", "request", "ease of use"),
    ("★5 — delivery late", "good but delivery late", "request", "delivery"),
    ("★5 — Airl link hotel", "One of the best place to stay staff and hotel 10/10", "praise", ""),  # one passing word is not a theme
    ("★2 — No refund", "Money was debited twice", "complaint", "refunds"),
    ("★5 — It was free", "I think the game glitched and it made it free", "praise", "")])
def test_reviews(title, text, event, theme):
    assert (events.review_event(title, text, 0.1), events.review_theme(title, text)) == (event, theme)


def test_names():
    assert subject.mentions("Swiggy's Instamart to cut 340 jobs", ["Swiggy Instamart"]) == 1
    assert subject.mentions("Honda Elevate facelift: the Elevate gets a new grille", ["Elevate"]) == 0
    assert subject.mentions("Elevate launches a new course", ["Elevate"]) == 1
    assert subject.mentions("MarQ by Flipkart 32 inch Full HD Monitor", ["Marq"]) == 0


def test_an_app_has_to_carry_the_whole_name():
    assert not discovery.is_app_of("Danimals", "danimals.com", {"trackName": "Hybrid Animals", "sellerName": "Abstract Software"})
    assert discovery.is_app_of("bigbasket", "bigbasket.com", {"trackName": "Big Basket: Grocery App"})
    assert discovery.is_app_of("Tata 1mg", "1mg.com", {"trackName": "TATA 1mg - Healthcare App"})


def test_the_model_speaks_only_when_it_is_sure():
    assert events.choose({"rule": 0.7, "launch": 0.3}) == ("rule", 0.7)
    assert events.choose({"price_up": 0.35, "shortage": 0.3, "launch": 0.35})[0] == "about_prices"  # the topic is clear, the event is not
    assert events.choose({"rule": 0.3, "launch": 0.4, "ipo": 0.3})[0] == "other"
    found = events.detect("Telangana martial art to take centre stage at the games")
    assert found["event"] in events.EVENTS and 0 < found["impact"] <= 1


def test_the_buyer_is_not_the_one_being_bought():
    text = "Larsen & Toubro will acquire Mitsubishi's remaining 49% stakes in two joint ventures."
    n = _note("L&T to buy Mitsubishi's 49% stakes in two joint ventures", "competitor", "Larsen & Toubro", text=text)
    assert "Larsen & Toubro is buying another business" in n["why_it_matters"]


def _note(title, kind="market", name="the market", relevance=0.9, source="bing_news", text=""):
    it = {"title": title, "snippet": text, "relevance": relevance, "polarity": "neutral", "urgency": 0.5, "significant": 1, "source_id": None,
          "url": "", "publisher": "", "published_at": None}
    return analysis._rule_interpretation(1, it, {}, {"kind": kind, "name": name}, "Licious", source)["interpretation"]


def test_note_says_what_happened_and_to_whom():
    n = _note("Swiggy Instamart cuts 340 roles", "competitor", "Swiggy Instamart")
    assert "Swiggy Instamart is cutting jobs" in n["why_it_matters"] and "pay" not in n["why_it_matters"]
    n = _note("Coca-Cola launches zero-caffeine Coke in India, rolls out on Zepto", "competitor", "Zepto")
    assert "can be bought or used through Zepto" in n["why_it_matters"]
    n = _note("Licious raises $50 million", "own", "Licious")
    assert "raised or invested around Licious" in n["why_it_matters"]


def test_news_without_a_link_is_not_called_our_market():
    title = "Special session of Parliament: Congress issues whip to party MPs"
    assert "no clear link to what Licious does" in _note(title, relevance=0.05, source="rss")["why_it_matters"]
    weak = _note("Supreme Court issues directions on warning labels for packaged foods", relevance=0.3, source="rss")["why_it_matters"]
    assert "Rules or official decisions" in weak and "looks weak" in weak
    assert not insight.matters("rule", "market", "doer", "far")
    assert not insight.matters("shares", "competitor", "doer", "near")  # our own note says there is nothing to do


def test_every_event_has_a_note():
    for event in events.EVENTS:
        assert event in insight.COMPETITOR
        assert event in insight.MARKET or event in ("praise", "webpage", "their_post", "buying")
    for table in insight.TABLES.values():
        for why, do in table.values():
            assert "{" not in (why + do).format(who="A", us="B", theme="")


def test_saved_notes_are_written_again_once_after_an_update(monkeypatch):
    it = db.one("SELECT id, company_id FROM items WHERE title LIKE 'Swiggy Instamart layoffs%'")
    ai = db.one("SELECT id, analysis FROM items WHERE analysed_by NOT IN ('built-in ML', 'rule-based', 'x') AND id!=? LIMIT 1", (it["id"],))
    db.update("items", it["id"], {"analysis": {"interpretation": {"why_it_matters": "It is changing what customers pay."}}, "analysed_by": "built-in ML"})
    db.execute("DELETE FROM llm_cache WHERE provider='notes'")
    assert analysis.upgrade_notes() == db.scalar("SELECT COUNT(*) FROM companies")
    assert "cutting jobs" in db.loads(db.scalar("SELECT analysis FROM items WHERE id=?", (it["id"],)))["interpretation"]["why_it_matters"]
    if ai:
        assert db.scalar("SELECT analysis FROM items WHERE id=?", (ai["id"],)) == ai["analysis"]
    assert analysis.upgrade_notes() == 0
    monkeypatch.setattr(insight, "VERSION", "next")
    assert analysis.upgrade_notes(seconds=-1) == 0  # no time left: it waits for the next start


def test_the_same_advice_is_given_once():
    def it(n, title, do):
        return {"id": n, "title": title, "score": 1 - n / 10, "topic": "people", "polarity": "neutral", "urgency": 0.5, "novelty": 0.5, "snippet": "",
                "explanation": "", "analysis": db.json.dumps({"interpretation": {"why_it_matters": "w", "consider": do}})}
    syn = brief._rule_synthesis(1, [it(1, "A cuts jobs", "Look at who is leaving."), it(2, "A lays off staff", "Look at who is leaving."),
                                    it(3, "B shares fall", insight.NOTHING), it(4, "C launches", "Try it.")], {}, {}, {})
    assert [a["action"] for a in syn["actions"]] == ["Look at who is leaving.", "Try it."]
    assert len(syn["actions"][0]["signal_ids"]) == 2
