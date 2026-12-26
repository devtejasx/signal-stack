"""Writes the "why it matters" and "what to do" notes without a language model.

The note depends on two things the models decide: what kind of event it is (price change, launch, complaint ...) and who it
is about (us, a competitor, the market). It never adds a fact: names and numbers come from the record itself.
"""
from __future__ import annotations

from ..textutil import truncate

AREA = {"regulation": "compliance", "pricing": "pricing", "product_launch": "product", "funding": "strategy",
        "partnership": "partnerships", "expansion": "strategy", "complaint": "customer_success", "demand_data": "marketing",
        "people": "operations", "technology": "product", "acquisition": "strategy"}

# (why it matters, what to do). {who} = who it is about, {us} = our company.
COMPETITOR = {
    "pricing": ("{who} is changing what customers pay. Buyers who compare the two may ask {us} about price.",
                "Compare {who}'s new price with yours and prepare one clear answer for customers."),
    "product_launch": ("{who} is launching something new, which can win customers who also consider {us}.",
                       "Try {who}'s launch, list what it does better, and decide whether to match it or stand apart."),
    "funding": ("{who} has fresh money and may spend it on marketing, hiring or lower prices.",
                "Watch {who}'s ads and job posts this month and protect your most valuable customers first."),
    "partnership": ("{who} is reaching new customers through a partner.",
                    "Check whether the same partner, or a similar one, would also work with {us}."),
    "expansion": ("{who} is growing into new places or customer groups that {us} may also want.",
                  "Check whether this overlaps with your own plans and decide where to respond."),
    "acquisition": ("A deal involving {who} can change who the strongest player is.",
                    "Note what {who} gains from the deal and which of your customers it affects."),
    "people": ("Staff changes at {who} can hint at a new direction or at trouble.",
               "See which roles are changing at {who}; it may be a good moment to hire."),
    "complaint": ("Customers are unhappy with {who}. {us} can win them by being better at exactly this.",
                  "Check that {us} does not have the same problem, then mention your strength here in your messaging."),
    "praise": ("Customers like this about {who}. It shows what people expect from {us} too.",
               "Check whether {us} offers the same thing and close the gap if not."),
    "regulation": ("A rule or legal matter affects {who}. The same rule may apply to {us}.",
                   "Ask your compliance lead whether this also applies to you."),
    "demand_data": ("New numbers about {who} show where demand is moving.",
                    "Compare these numbers with your own and see where you are ahead or behind."),
    "technology": ("{who} is using technology that could change what customers expect.",
                   "Decide whether this technology would help your own customers."),
    "other": ("News about {who}, which customers compare with {us}.", "Read it and decide whether {us} needs to respond."),
}
OWN = {
    "complaint": ("This is feedback about {us}. If more customers feel the same, it can cost you trust and renewals.",
                  "Reply to the customer, find the cause, and count how many others report it."),
    "praise": ("Customers value this about {us}. It is worth repeating in your marketing.",
               "Ask for permission to use this as a testimonial."),
    "regulation": ("This rule or legal matter names {us} directly.", "Ask your compliance lead for the impact and the deadline."),
    "other": ("This is public coverage of {us}, so customers and partners may ask about it.",
              "Prepare a short, consistent answer for your team."),
}
MARKET = {
    "regulation": ("A rule in your market is changing. It can affect how {us} sells, reports or operates.",
                   "Check the start date and list what {us} would have to change."),
    "pricing": ("Prices in your market are moving, which changes what customers expect to pay.",
                "Compare this with your own pricing before your next review."),
    "product_launch": ("A new product in your market can change what customers expect from {us}.",
                       "See whether it solves the same problem you do."),
    "funding": ("Investors are putting money into your market, so expect more competition.",
                "Check whether the funded company targets your customers."),
    "partnership": ("Companies in your market are teaming up, which can open or close sales channels.",
                    "See whether a similar partnership is open to {us}."),
    "expansion": ("Players in your market are growing into new areas.", "Check whether this touches your most important region."),
    "acquisition": ("Your market is consolidating, which can change suppliers, partners and rivals.",
                    "Note who gets stronger and whether you depend on them."),
    "people": ("Hiring and job cuts show how healthy your market is.", "Use it when you plan your own hiring."),
    "complaint": ("Customers in your market are describing a problem that {us} could solve.",
                  "Check whether {us} solves this problem and say so clearly."),
    "demand_data": ("New numbers show how demand in your market is changing.", "Compare them with your own growth."),
    "technology": ("A technology shift in your market can change how {us} works.", "Decide whether to test it, and with which customers."),
    "other": ("General news from your market.", "No action needed yet; keep an eye on it."),
}
TABLES = {"competitor": COMPETITOR, "own": OWN, "market": MARKET, "internal": OWN}


def write_note(item: dict, subject: dict, us: str, topic: str, polarity: str, urgency: float, matched: str = "",
               priority: str = "") -> dict:
    kind = subject.get("kind", "market")
    key = topic
    rating = (item.get("title") or "")[:2]
    if (rating in ("★4", "★5") or (item.get("sentiment") or 0) > 0.4) and topic in ("complaint", "other", "technology", "demand_data") \
            and str(item.get("publisher") or "").startswith("App Store"):
        key = "praise"
    elif rating in ("★1", "★2"):
        key = "complaint"
    table = TABLES.get(kind, MARKET)
    why, do = table.get(key) or table["other"]
    who = subject.get("name") or "a competitor"
    why, do = why.format(who=who, us=us), do.format(who=who, us=us)
    if matched and kind == "market":
        why += f" It is close to what you do: {truncate(matched, 60)}."
    if priority:
        why += f" It also touches your priority “{truncate(priority, 80)}”."
    return {"what_happened": item.get("title"), "why_it_matters": why, "business_area": AREA.get(topic, "strategy"),
            "polarity": polarity, "urgency": "high" if urgency > 0.7 else "medium" if urgency > 0.45 else "low", "consider": do}
