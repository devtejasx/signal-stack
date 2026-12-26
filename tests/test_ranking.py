"""What does the company do, who are its rivals, and which news matters? The causes behind wrong "important" news."""
import pytest

from signalstack import analysis, db, discovery
from signalstack.ml import importance, industries, niches, profile_builder


def _profile(name, domain, **k):
    return profile_builder.build(name, f"https://{domain}", domain, **k)


def test_the_niche_list_is_complete():
    labels = [n["label"] for n in niches.table()]
    assert len(labels) == len(set(labels)) and {n["industry"] for n in niches.table()} == set(industries.INDUSTRIES)
    assert all(len(n["search"]) == 3 and len(n["about"]) > 20 for n in niches.table())


def test_own_words_beat_the_built_in_list():
    """The list calls Lenskart a manufacturer; its app and its description say eyewear."""
    p = _profile("Lenskart", "lenskart.com", known={"industry": "industrial", "country": "India", "about": "Indian eyewear e-commerce company."},
                 apps=[{"name": "Lenskart: Eyewear", "genre": "Shopping"}], news=["Lenskart shares fall 3% after block deal"])
    assert p["niche"] == "Eyewear and eye care" and "eyewear" in p["category_keywords"]
    assert not any("machine" in x or "steel" in x for x in p["market_topics"] + p["customer_problem_queries"])


@pytest.mark.parametrize("title,description,niche", [
    ("Strava | Running, Cycling & Hiking App", "Track your runs and rides, plan routes and share workouts with athletes.", "Fitness and running apps"),
    ("HelloFresh Meal Kits", "Get fresh ingredients and easy recipes delivered weekly to your home.", "Meal kits and diet food"),
    ("Home cleaning, plumbers and electricians", "Trusted professionals at your doorstep for home repair and beauty services.", "Home services")])
def test_niche_from_a_homepage(title, description, niche):
    assert _profile("Acme", "acme.com", title=title, description=description)["niche"] == niche


def test_only_the_list_is_known():
    p = _profile("Infosys", "infosys.com", known={"industry": "it_services", "country": "India", "about": "Indian multinational technology company. Offers Finacle, Panaya."})
    assert p["industry_key"] == "it_services"


def test_a_taxi_app_is_no_rival_of_a_scooter_maker():
    ours = {"niche": "Electric scooters and motorcycles", "summary": "We make electric scooters with a long range and fast charging.", "offerings": [], "category_keywords": ["electric scooters"],
            "coverage": {"level": "good"}}
    taxi = {"meta": {"title": "Rapido: Bike-Taxi, Auto & Cabs", "description": "Book a ride with bike taxis, autos and cabs near you", "headings": []}, "homepage_text": "Book a ride. Drivers near you."}
    maker = {"meta": {"title": "Ola Electric scooters", "description": "Electric scooters with long range, fast charging and smart features", "headings": []}, "homepage_text": "Test ride our electric scooter."}
    assert not discovery._same_business(1, ours, taxi)[0]
    assert discovery._same_business(1, ours, maker)[0]


FACTS = {"kind": "market", "review": False, "niche": 0.4, "words": 0.4, "relevance": 0.6, "impact": 0.7, "near": "near", "credibility": 0.7, "corroborations": 0}


def test_who_and_what_decide_the_importance():
    def chance(**k):
        return importance.probability({**FACTS, **k})
    assert chance(kind="own") > chance(kind="competitor") > chance() > chance(near="far")
    assert chance(impact=0.9) > chance(impact=0.3)
    assert chance(kind="competitor", review=True, relevance=1.0, impact=0.7) < importance.IMPORTANT < chance(kind="competitor", impact=0.8)


def test_a_single_review_is_never_called_important():
    for c in db.q("SELECT id FROM companies"):
        db.execute("UPDATE items SET analysed_by=NULL, analysis=NULL WHERE company_id=? AND title LIKE ?", (c["id"], "★%"))
        analysis.score_items(c["id"])
    assert db.scalar("SELECT COUNT(*) FROM items WHERE title LIKE ?", ("★%",)) > 20
    assert db.scalar("SELECT COUNT(*) FROM items WHERE title LIKE ? AND significant=1", ("★%",)) == 0
    assert "reviews count together" in db.scalar("SELECT explanation FROM items WHERE title LIKE ? LIMIT 1", ("★%",))


def test_uploaded_rows_do_not_push_the_news_down():
    cid = db.scalar("SELECT id FROM companies WHERE name='MeetUniversity'")
    analysis.score_items(cid)
    top = db.q("SELECT category FROM items WHERE company_id=? AND significant=1 AND dup_of IS NULL ORDER BY score DESC LIMIT 4", (cid,))
    assert all(t["category"] != "internal" for t in top)
    assert db.scalar("SELECT COUNT(*) FROM items WHERE company_id=? AND category='internal' AND significant=1", (cid,)) > 5  # they stay in the report


def test_ranking_page_numbers():
    from signalstack import evaluate
    r = evaluate.ranking_test()
    assert len(r["companies"]) == 6 and r["now"]["top10"] > 2 * r["before"]["top10"] and r["now"]["competitors"] > r["before"]["competitors"]
