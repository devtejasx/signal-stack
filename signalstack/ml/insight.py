"""Writes the "why it matters" and "what to do" notes without a language model.

A note depends on four things, all decided before it is written: which event the record reports (ml/events.py), who it is about (us, a
competitor, the market), what part that company plays in it, and how close the news is to what we do. Every sentence is worded so that it
follows from these four and nothing else. It never adds a fact: names and numbers come from the record itself.
"""
from __future__ import annotations

from ..textutil import truncate
from . import events

VERSION = "3"  # raise it when the wording or the rules change: stored notes are then written again at the next start

AREA = {"regulation": "compliance", "pricing": "pricing", "product_launch": "product", "funding": "strategy",
        "partnership": "partnerships", "expansion": "strategy", "complaint": "customer_success", "demand_data": "marketing",
        "people": "operations", "technology": "product", "acquisition": "strategy"}
NOTHING = "No action needed."

# event -> (why it matters, what to do). {who} = who it is about, {us} = our company, {theme} = " about refunds" or nothing.
COMPETITOR = {
    "shutdown": ("{who} is closing or stopping something. The customers it leaves need another option, and that can be {us}.",
                 "Reach out this week to the customers {who} is leaving behind."),
    "layoffs": ("{who} is cutting jobs. That often means cost pressure or a new plan, and its service can suffer for a while.",
                "Look at who is leaving {who} for your open roles, and watch whether its service gets worse."),
    "leadership": ("{who} has a change in its leadership. New leaders often change products, prices or priorities.",
                   "Note who it is and what they did before, then watch {who} for changes over the next three months."),
    "ipo": ("This is about {who} selling shares to the public (an IPO). It can bring {who} a lot of money, and its filings show its real numbers.",
            "Read the filing when it is out. It shows {who}'s costs, growth and risks."),
    "takeover": ("This is about a takeover, merger or stake deal around {who}. A new owner can change its plans, prices and service.",
                 "Note who would gain control, and be ready for customers of {who} who do not like the change."),
    "buying": ("{who} is buying another business. That can bring it new customers, skills or places that {us} may also want.",
               "Find out what {who} gains from the deal and which of your customers it can now reach."),
    "opinion": ("This is an opinion or analysis about {who} or its market, not something that has just happened.", "Read it if you follow {who} closely."),
    "funding": ("This is about money raised or invested around {who}. It may have more to spend on marketing, hiring or lower prices.",
                "Watch {who}'s ads and job posts this month and look after your most valuable customers first."),
    "trouble": ("{who} has money problems. Its customers and partners may start to look for a safer choice.",
                "Show customers of {who} that {us} is stable, and check whether you depend on the same partners."),
    "price_up": ("Prices or costs around {who} are going up. Its price-sensitive customers may start to look at {us}.",
                 "Show clearly what customers pay with {us} compared with {who}."),
    "price_down": ("{who} is winning customers with lower prices or discounts. Buyers may ask {us} to match them.",
                   "Decide now whether to match {who}'s offer or to explain why {us} is worth more."),
    "price": ("{who} is changing what customers pay. Buyers who compare the two may ask {us} about price.",
              "Compare {who}'s new price with yours and prepare one clear answer for customers."),
    "outage": ("{who} has a technical, safety or privacy problem. Its customers may worry, and yours may ask the same question.",
               "Check that {us} does not have the same problem, and prepare a short answer for customers."),
    "penalty": ("{who} is in a legal case or under official action. The same kind of check could reach {us}.",
                "Find out what the case is about and check that {us} is on the safe side of it."),
    "approval": ("{who} has official permission for something. It may now offer things that {us} also sells or plans.",
                 "Find out what {who} may do now and whether {us} needs the same permission."),
    "shortage": ("Something that {who} needs is running short. It can raise its costs or delay its orders.", "Check whether {us} depends on the same supply."),
    "rates": ("This is about interest rates around {who}. They change what loans and savings cost its customers.", "Check what the same change means for {us}."),
    "rule": ("A rule or an official decision affects {who}. The same rule may apply to {us}.",
             "Ask your compliance lead whether this also applies to you."),
    "results_up": ("{who}'s numbers are growing, so it is winning business that {us} may also want.",
                   "Find out which product, city or customer group drives {who}'s growth."),
    "results_down": ("{who}'s numbers are getting worse. It may cut costs, raise prices or fight harder for customers.",
                     "Find out where {who} is losing business and whether {us} can win it."),
    "results": ("{who} has shared business numbers. They show where it is strong and where it is weak.",
                "Compare these numbers with your own and see where you are ahead or behind."),
    "shares": ("This is about {who}'s shares on the stock market. It shows what investors think, not a change for customers.", NOTHING),
    "launch": ("{who} is bringing out something new, which can win customers who also consider {us}.",
               "Try what {who} launched, list what it does better, and decide whether to match it or stand apart."),
    "campaign": ("{who} is running new advertising to reach customers that {us} may also want.",
                 "See which promise {who} makes in its ads and whether {us} has a better answer."),
    "partnership": ("{who} is working with a partner, which can bring it new customers or skills.",
                    "Check whether the same partner, or a similar one, would also work with {us}."),
    "expansion": ("{who} is growing into new places, products or customer groups that {us} may also want.",
                  "Check whether this overlaps with your own plans and decide where to respond."),
    "demand_up": ("These are new numbers about {who} or its customers. They show where demand is growing.",
                  "Compare these numbers with your own and see where you are ahead or behind."),
    "demand_down": ("These are new numbers about {who} or its customers. They show where demand is getting weaker.",
                    "Compare these numbers with your own and see where you are ahead or behind."),
    "study": ("This is a study or report that names {who}. It shows how the market is doing or what customers want.",
              "Compare the findings with what you know about your own customers."),
    "complaint": ("People are unhappy with {who}{theme}. {us} can win them by being better at exactly this.",
                  "Check that {us} does not have the same problem{theme}, then mention your strength here in your messaging."),
    "praise": ("Customers like {who}{theme}. It shows what people expect from {us} too.",
               "Check whether {us} is as good{theme}, and close the gap if not."),
    "request": ("A customer wants something to be better at {who}{theme}. If {us} already offers it, that is a reason to switch.",
                "Check whether {us} already does this well{theme}, and say so if it does."),
    "technology": ("This is about technology around {who} that could change what customers expect.",
                   "Decide whether this technology would help your own customers."),
    "shift": ("{who} is changing the way it works. That can change what customers expect, or how hard it competes with {us}.",
              "Find out what {who} is changing and why, and whether the same reason applies to {us}."),
    "about_numbers": ("This story has new numbers about {who} or its market. They show how business is going.", "Compare them with your own numbers."),
    "about_prices": ("This is about prices or costs around {who}. Buyers who compare the two may ask {us} about price.",
                     "Check what changed and prepare one clear answer for customers."),
    "about_rules": ("This is about {who} and a rule, a court or an authority. The same may apply to {us}.", "Find out what it is about and whether it also applies to you."),
    "about_money": ("This is about the money or the owners of {who}. It can change what {who} is able to do next.", "Note what changes, and watch {who} for the next step."),
    "plans": ("{who} is showing where it wants to go next.", "Compare this plan with yours and prepare for the places where they overlap."),
    "award": ("{who} is getting public recognition, which can make it look more trustworthy to buyers.",
              "Collect your own proof: ratings, awards and customer stories."),
    "comparison": ("This story compares {who} with others. Many buyers read such comparisons before they choose.",
                   "Check whether {us} is part of the comparison and what it says about price and quality."),
    "guide": ("This is a guide, a list or a product page, not news. It names {who}, so buyers can find {who} there.",
              "Check whether {us} should also appear there."),
    "interview": ("This is a story about {who} or its people. It does not change what customers get.", NOTHING),
    "webpage": ("{who} changed its own website. That can show a new offer, price or message.", "Open the page and see what is different."),
    "their_post": ("{who} published this on its own site. It shows which questions and customers it wants to win.",
                   "See whether {us} answers the same question on your own site."),
    "discussion": ("Someone mentioned {who} in an online discussion. It is one person's view, not news.", NOTHING),
    "other": ("This story is about {who}, which customers compare with {us}. We could not tell from it what is changing.",
              "Read it if you follow {who} closely."),
}
# The competitor is in the story, but it is not the one doing it.
PLACE = ("Something new can be bought or used through {who}. That gives customers one more reason to choose it.",
         "Check whether {us} should offer the same thing or work with the same brand.")
VOICE = ("{who} is only quoted here, about another company's shares. It says nothing new about {who}.", NOTHING)
NAMED = ("{who} is mentioned in this story, but it is not the main subject.", "Read it only if you follow {who} closely.")

OWN = {
    "complaint": ("This is criticism of {us}{theme}. If more customers feel the same, it can cost you trust and sales.",
                  "Reply, find the cause, and count how many others report it."),
    "request": ("A customer of {us} wants something to be better{theme}.", "Count how many others ask for it before you plan the work."),
    "praise": ("Customers value this about {us}. It is worth repeating in your marketing.", "Ask for permission to use this as a testimonial."),
    "outage": ("This is about a technical, safety or privacy problem at {us}. Customers will want to know that it is solved.",
               "Prepare one clear public answer: what happened, who is affected, what you did."),
    "penalty": ("{us} is named in a legal case or an official action. Customers, partners and investors may ask about it.",
                "Agree on one short answer with your lawyer and give it to the whole team."),
    "rule": ("This rule or official decision names {us} directly.", "Ask your compliance lead for the impact and the deadline."),
    "launch": ("This is coverage of something new from {us}. It is a good moment to tell more customers about it.",
               "Share it with customers and note which questions come back."),
    "expansion": ("This is coverage of {us} growing into new places, products or customer groups.", "Use it to reach customers there, and check that it says the right things."),
    "partnership": ("This is coverage of {us} working with a partner. It can bring trust and new customers.", "Agree with the partner on one message and share it."),
    "funding": ("This is about money raised or invested around {us}. Customers, staff and competitors will read it.", "Prepare one clear answer: what the money is for and what changes for customers."),
    "ipo": ("This is about {us} selling shares to the public (an IPO). Investors, staff and customers may ask about it.", "Check with your lawyer what may be said, and give the team one answer."),
    "takeover": ("This is about a takeover, merger or stake deal around {us}. Customers and staff may ask what it changes.", "Prepare one clear answer: what changes and what stays the same."),
    "buying": ("This is about {us} buying another business. Customers and staff of both sides may ask what it changes.", "Prepare one clear answer: what changes and what stays the same."),
    "opinion": ("This is an opinion or analysis about {us}, not something that has just happened. Customers and investors may read it.", "Check that the facts in it are right."),
    "results_up": ("This is about the business numbers of {us}, and they are going up. It can build trust with customers and investors.", "Use the numbers in your sales talks, with the source."),
    "results_down": ("This is about the business numbers of {us}, and some are getting worse. Customers, staff and investors may ask about it.", "Prepare a short, honest answer about the reason and the plan."),
    "results": ("This is about the business numbers of {us}. Customers, staff and investors may ask about them.", "Prepare a short answer that explains the numbers."),
    "plans": ("This is about what {us} wants to do next. Customers, staff and competitors can now measure you by it.", "Check that the plan is described correctly and that the team knows it."),
    "award": ("{us} is getting public recognition. It can make new customers trust you more.", "Show it on your website and in your sales talks."),
    "interview": ("This is a story about the people of {us}. It shapes how customers and future staff see you.", "Share it if it shows {us} the way you want to be seen."),
    "shares": ("This is about the shares of {us} on the stock market. Investors and staff may ask about it.", "Prepare a short, consistent answer for your team."),
    "guide": ("This is a guide, a list or a product page that names {us}. Buyers may read it before they choose.", "Check that what it says about {us} is right and up to date."),
    "comparison": ("This story compares {us} with others. Buyers may read it before they choose.", "Check that what it says about {us} is right and up to date."),
    "discussion": ("Someone mentioned {us} in an online discussion. It is one person's view, not news.", NOTHING),
    "other": ("This is public coverage of {us}, so customers and partners may ask about it.", "Prepare a short, consistent answer for your team."),
}
MARKET = {
    "shutdown": ("A company or service is closing or stopping. If its customers are like yours, they now need another option.",
                 "Check whether {us} can serve the customers it leaves behind."),
    "layoffs": ("Job cuts like these show cost pressure. They also mean that skilled people are looking for work.", "Use it when you plan your own hiring."),
    "leadership": ("A company has a change in its leadership. It matters to {us} only if you work or compete with that company.", NOTHING),
    "ipo": ("A company is selling shares to the public (an IPO). It shows how much investors believe in this kind of business.", NOTHING),
    "takeover": ("This is about companies being bought or merged. It can change suppliers, partners and rivals.",
                 "Note who gets stronger and whether {us} depends on them."),
    "opinion": ("This is an opinion or analysis, not something that has just happened. It can give ideas for {us}.", "Read it when you plan your next steps."),
    "funding": ("This is about money raised by or invested in a company. If it targets your customers, expect more competition.",
                "Check whether the company targets the same customers as {us}."),
    "trouble": ("This is about a business under money pressure. It shows how healthy this market is.", "Check whether {us} depends on the companies named."),
    "price_up": ("Prices or costs are going up. It can raise what {us} pays, or what customers are ready to pay.",
                 "Check which of your own costs or prices this touches before your next review."),
    "price_down": ("Prices are going down, or discounts are in the news. It can lower what {us} pays, or make customers expect more for their money.",
                   "Check which of your own costs or prices this touches before your next review."),
    "price": ("Prices are changing. That can change what customers expect to pay.", "Compare this with your own pricing before your next review."),
    "outage": ("This is about a technical, safety or privacy problem elsewhere. Customers may ask whether {us} is safe from it.",
               "Check that {us} does not have the same problem."),
    "penalty": ("A court, regulator or other authority is taking action here. If {us} does something similar, the same check could reach you.",
                "Find out what the action is about and check that {us} is on the safe side of it."),
    "approval": ("An authority has given permission to a company or a product. It can bring a new rival or a new option into the market.",
                 "Check what it may do now, and whether {us} needs the same permission."),
    "shortage": ("Something is running short. It can raise costs or delay orders for companies like {us} and their suppliers.",
                 "Ask your suppliers now whether it touches what {us} buys."),
    "rates": ("This is about interest rates. They change what loans and savings cost, so customers may spend or borrow differently.",
              "Check what it means for the costs of {us} and for what customers can afford."),
    "rule": ("Rules or official decisions are changing. If they apply to {us} or its customers, they can change what you sell and how you work.",
             "Check the start date and list what {us} would have to change."),
    "results_up": ("Sales or profits are growing at a company here. It shows where customers are spending more.", "See what is driving the growth and whether {us} can use it too."),
    "results_down": ("Sales or profits are falling here. It is an early sign that customers or budgets are getting tighter.",
                     "Check whether you see the same with your own customers."),
    "results": ("These are business numbers from a company here. They show how healthy this market is.", "Compare them with your own growth."),
    "shares": ("This is about share prices on the stock market. It shows what investors think, not a change for the customers of {us}.", NOTHING),
    "launch": ("Something new is starting here: a product, a service or a programme. It can change what customers expect from {us}.",
               "See whether it solves the same problem that {us} solves."),
    "campaign": ("This is about advertising by another brand. It can give ideas for how to reach customers.", NOTHING),
    "partnership": ("Two organisations are starting to work together. It can open or close a way to reach customers.",
                    "See whether a similar partnership is open to {us}."),
    "expansion": ("Someone is growing into new places, products or customer groups. It shows where others see demand.",
                  "Check whether this touches your most important region or customers."),
    "demand_up": ("New numbers show growth here. It is a sign of where demand is going.", "Compare them with your own growth."),
    "demand_down": ("New numbers show a fall here. It can be an early sign of fewer customers or smaller budgets.",
                    "Check whether you see the same drop, and which customers you can still win."),
    "study": ("This is a study or report. It shows how the market is doing or what customers want.", "Compare the findings with what you know about your own customers."),
    "complaint": ("People are unhappy about something here. If {us} does this better, it is worth saying so.",
                  "Check whether {us} has the same problem or already solves it."),
    "request": ("Someone is asking for something better. If {us} offers it, it is worth saying so.", "Check whether {us} already solves this."),
    "technology": ("This is about technology that could change how companies like {us} work.", "Decide whether to test it, and with which customers."),
    "shift": ("The way this market works seems to be changing. It can change what customers expect, or who {us} competes with.",
              "Read it and decide whether your plan for the next months still fits."),
    "about_numbers": ("This is about new numbers from this market. They show how demand or business is going.", "Compare them with your own numbers."),
    "about_prices": ("This is about prices or costs. They can change what {us} pays, or what customers are ready to pay.",
                     "Check which of your own costs or prices this touches."),
    "about_rules": ("This is about a rule, a court or an authority. If it applies to {us} or its customers, it can change how you work.",
                    "Find out whether it applies to {us}, and from when."),
    "about_money": ("This is about money or ownership of companies. It can show who gets stronger in this market.", "Check whether the companies named matter to {us}."),
    "plans": ("This is about plans, not something that has happened yet.", "Keep an eye on whether the plan becomes real."),
    "award": ("This is about public recognition for others. It shows what gets attention in this field.", NOTHING),
    "comparison": ("This story compares products or companies. Buyers read such comparisons before they choose.", "Check whether {us} should be part of it."),
    "guide": ("This is a guide, a list or a product page, not news. Buyers may read it before they choose.", "Check whether {us} should appear there."),
    "interview": ("This is a story about people, not about a change in the market.", NOTHING),
    "discussion": ("This is one person's comment in an online discussion, not news.", NOTHING),
    "other": ("This is background news. We could not tell from it what would change for {us}.", "No action needed yet; keep an eye on it."),
}
FAR = ("This looks like general news. We found no clear link to what {us} does.", NOTHING)
WEAK = " The link to {us} looks weak."
TABLES = {"competitor": COMPETITOR, "own": OWN, "market": MARKET, "internal": OWN}

_GOOD_FOR_US = {"shutdown", "layoffs", "trouble", "price_up", "outage", "complaint", "request", "results_down"}  # when it happens to a competitor
_BAD_FOR_US = {"launch", "buying", "campaign", "funding", "ipo", "expansion", "partnership", "price_down", "price", "results_up", "award", "plans"}


def closeness(item: dict, kind: str, source_type: str) -> str:
    """How near is market news to what we do? near | weak | far

    A search result was found with words about this company, so it needs little more. A general news feed carries everything, so there
    the record itself has to show the link.
    """
    if kind != "market":
        return "near"
    rel = item.get("relevance") or 0
    far, near = (0.28, 0.5) if source_type in ("rss", "gdelt", "") else (0.1, 0.2)
    return "far" if rel < far else "weak" if rel < near else "near"


def matters(event: str, kind: str, part: str, near: str) -> bool:
    """Can this be shown as important at all? Not when our own note would say that there is nothing to do."""
    if near == "far" or part in ("voice", "named"):
        return False
    table = TABLES.get(kind, MARKET)
    return kind == "own" or (table.get(event) or table["other"])[1] != NOTHING


def polarity_of(event: str, kind: str, part: str, fallback: str) -> str:
    """Good or bad for us? A rival's trouble is our chance; the same trouble at home is a threat."""
    if part in ("voice", "named"):
        return "neutral"
    if kind == "competitor":
        return "opportunity" if event in _GOOD_FOR_US else "threat" if event in _BAD_FOR_US or part == "place" else "neutral"
    if kind == "own" and event in _GOOD_FOR_US | {"penalty"}:
        return "threat"
    if kind == "own" and event in _BAD_FOR_US | {"praise"}:
        return "opportunity"
    if kind == "market" and event in ("demand_up", "demand_down"):
        return "opportunity" if event == "demand_up" else "threat"
    return "neutral" if event in ("shares", "guide", "interview", "discussion", "award", "campaign") else fallback


def write_note(item: dict, subject: dict, us: str, found: dict, part: str = "doer", near: str = "near", polarity: str = "neutral",
               urgency: float = 0.5, matched: str = "", priority: str = "") -> dict:
    kind, event = subject.get("kind", "market"), found["event"]
    table = TABLES.get(kind, MARKET)
    why, do = table.get(event) or table["other"]
    if kind == "competitor" and part != "doer":
        why, do = {"place": PLACE, "voice": VOICE}.get(part, NAMED)
    if near == "far":
        why, do = FAR
    theme = events.review_theme(item.get("title") or "", item.get("snippet") or "") if (item.get("title") or "").startswith("★") else ""
    words = {"who": subject.get("name") or "a competitor", "us": us, "theme": f" when it comes to {theme}" if theme else ""}
    why, do = why.format(**words), do.format(**words)
    if near == "weak":
        why += WEAK.format(us=us)
    if matched and kind == "market" and near == "near":
        why += f" It is close to what you do: {truncate(matched, 60)}."
    if priority and near == "near":
        why += f" It also touches your priority “{truncate(priority, 80)}”."
    return {"what_happened": item.get("title"), "why_it_matters": why, "business_area": AREA.get(found["topic"], "strategy"), "event": event,
            "polarity": polarity, "urgency": "high" if urgency > 0.7 else "medium" if urgency > 0.45 else "low", "consider": do}
