"""What kind of event does a record report? Rules over whole phrases, headline first.

The first version counted single words anywhere in the text, so "layoffs as part of a cost-cutting exercise" was a price change and
"regulatory risks largely priced in" was a new rule. Four things are different here:

* A rule needs the phrase that makes the event ("cuts 340 jobs", "raises prices"), not one loose word.
* The headline decides. The text below it is only read when the headline names no event.
* When no rule fits, a small trained model may name the event from the meaning of the words, but only when it is sure (guess()).
* Rules are in groups. "cuts 340 jobs as losses widen" is about the jobs, because job cuts are the more specific event.
"""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np

from .embed import MODELS, embed

# event -> (topic used for filters and charts, how much such an event usually matters, 0-1)
EVENTS = {
    "shutdown": ("expansion", 0.8), "layoffs": ("people", 0.65), "leadership": ("people", 0.55), "ipo": ("funding", 0.7),
    "takeover": ("acquisition", 0.85), "buying": ("acquisition", 0.8), "opinion": ("other", 0.45),
    "approval": ("regulation", 0.75), "shortage": ("pricing", 0.75), "rates": ("pricing", 0.7), "funding": ("funding", 0.75), "price_up": ("pricing", 0.85), "price_down": ("pricing", 0.85),
    "price": ("pricing", 0.8), "outage": ("complaint", 0.7), "penalty": ("regulation", 0.85), "rule": ("regulation", 0.9),
    "results_up": ("demand_data", 0.65), "results_down": ("demand_data", 0.65), "results": ("demand_data", 0.6),
    "shares": ("demand_data", 0.4), "launch": ("product_launch", 0.8), "partnership": ("partnership", 0.7),
    "expansion": ("expansion", 0.7), "demand_up": ("demand_data", 0.7), "demand_down": ("demand_data", 0.7),
    "study": ("demand_data", 0.55), "complaint": ("complaint", 0.7), "technology": ("technology", 0.6), "award": ("other", 0.35), "interview": ("other", 0.35), "discussion": ("other", 0.35), "their_post": ("other", 0.4),
    "comparison": ("other", 0.45), "guide": ("other", 0.3), "praise": ("other", 0.5), "request": ("other", 0.55),
    "campaign": ("other", 0.45), "trouble": ("demand_data", 0.75), "shift": ("demand_data", 0.65), "plans": ("other", 0.55), "webpage": ("other", 0.5), "other": ("other", 0.4),
}

# When the exact event is unsure but its family is clear, the note says only that much ("this is about prices"), which is true more often.
FAMILY = {"about_numbers": ("demand_up", "demand_down", "demand", "results_up", "results_down", "results", "study"),
          "about_prices": ("price_up", "price_down", "price", "shortage", "rates"),
          "about_rules": ("rule", "penalty", "approval"),
          "about_money": ("funding", "ipo", "takeover", "shares", "trouble")}
EVENTS.update({"about_numbers": ("demand_data", 0.55), "about_prices": ("pricing", 0.65), "about_rules": ("regulation", 0.7),
               "about_money": ("funding", 0.5)})

_MONEY = r"(?:(?:us|a|c|s|hk|nz)?[$€£₹]\s?\d|(?:rs\.?|inr|usd|eur|gbp)\s?\d|\d[\d.,]*\s?(?:k|m|mn|bn|million|billion|crore|cr|lakh)\b)"
_STAFF = r"(?:jobs?|staff|employees|workers|roles|positions|workforce|headcount|people)"
_FEE = r"(?:pric(?:e|es|ing)|fees?|charges?|fares?|commissions?|brokerage|subscription(?: price| fee| cost)?s?|premiums?|tuition|cost of)"


def _gap(n: int) -> str:
    """Up to n words between two parts of a phrase."""
    return r"(?:[\w'’&.,%₹$€£-]+\s+){0," + str(n) + "}?"


_UP = r"(?:rise|rises|rose|rising|grow|grows|grew|growing|jump\w*|surg\w*|soar\w*|climb\w*|increase[sd]?|up \d[\d.,]*|doubl\w+|tripl\w+|gain\w*|record|higher|boom\w*|swell\w*|accelerat\w*|strengthen\w*|gather\w* pace)"
_DOWN = r"(?:fall|falls|fell|falling|drop\w*|declin\w*|slump\w*|plung\w*|shrink\w*|shrank|down \d[\d.,]*|slid\w*|slip\w*|lower|sink\w*|halv\w+|tumbl\w*|dip\w*|slow\w*|moderat\w*|weaken\w*|cool\w*)"

# Tier 1: phrases that can hardly mean anything else. Tier 2: clear events. Tier 3: broad ones. Tier 4: only the form of the headline. In a tier the first in the headline wins.
_RULES: list[tuple[int, str, str]] = [
    (1, "penalty", r"\b(?:gets? )?(?:court|interim) relief\b|\bgets? relief\b|\brelief from (?:\w+ ){0,2}court\b"),
    (1, "guide", r"^(?:the )?(?:\w+ )?(?:top|best) \d+\b|^(?:the )?\d+ (?:\w+ ){0,3}(?:best|ways|tips|things|reasons|steps|free|must|easy|ideas)\b|^\d+ top\b(?=.*\b(?:in|for|of) (?:\w+ )?(?:20\d\d|\w+$))(?!.*\bface)|^(?:the )?best [\w -]{3,60} (?:in|for|of) |^how (?:to|do|does|can|much|i)\b|"
                 r"^what (?:is|are)\b(?! (?:behind|next|driving|changing))|^what'?s the best\b|\b(?:full|complete|ultimate|beginner'?s?|buying|step[- ]by[- ]step) guide\b|^guide to\b|^should you\b|^explained:|\bwhat to do if\b|\bhow (?:it|they|the [\w -]+) works?\b|\bdirect[ -](?:plan|growth)\b|"
                 r"^(?:a )?beginner|\btips (?:for|to)\b|^why you should\b|^(?:reusable|global) .*\(20\d\d-20\d\d\)|(?<!regulatory )\breview:|(?<!under )\breview$|\branked\b(?=.*\b(?:20\d\d|for)\b)|^ranked\b"),
    (1, "shares", r"\btarget price\b|\bprice target\b|\bshare price\b|\bblock deals?\b|\bpre-open block\b|\bstocks? to (?:buy|watch|trade)\b|\bstock\b.*\b(?:buy|sell|hold)\b|\b(?:up|down)grades? to (?:buy|sell|hold|neutral)\b|\bstock split\b|\bshare sale\b|\b(?:sells?|sold|offload\w*|trims?) (?:[\w.%-]+ ){0,5}stakes?\b|\b(?:move|rally|drop|fall|rise) in [\w ]+ (?:stock|shares)\b|\bmultibagger\b"),
    (1, "demand_down", r"\bfunding (?:slows?|falls?|fell|drops?|declin\w+|slump\w*|dips?|shrinks?)\b"),
    (1, "study", r"\ba year of (?!.{0,20}reform)|\byear in review\b|\bin ?review\b|\b(?:trends|stories|moments|deals) that (?:shaped|defined|made)\b"),
    (2, "demand_up", r"\b\d[\d.]*(?:%| per ?cent) growth\b"),
    (2, "results_up", r"\bcross(?:es|ed)? (?:the )?[₹$€£]?\s?\d|\b(?:hits?|reach(?:es|ed)?|surpass(?:es|ed)?|tops?|adds?) (?:over |more than )?[₹$€£]?\d[\d.,]*\s?(?:k|m|mn|bn|million|billion|crore|cr|lakh)?\+? (?:\w+ ){0,2}(?:users|customers|accounts|downloads|orders|subscribers|members|clients|stores)\b|\bbecomes? (?:the )?(?:top|first|largest|biggest|no\.? ?1|number one)\b"),
    (1, "demand_up", r"\bmarket size\b|\b(?:sector|market|industry)\b[\w ']{0,25}\b(?:expansion|expands)\b|\bmarket (?:to (?:reach|hit|cross|touch|grow|surpass)|set to|worth|projected|forecast|outlook)\b|\bcagr\b|\b(?:market|sector|industry|commerce)\b.*\b(?:poised|set|expected|projected|likely) (?:for|to)\b.*\b(?:growth|grow|reach|double|billion|cross)\b"),
    (1, "interview", r"\brecalls? (?!\d|of\b)(?=.*\b(?:when|how|near|early|crisis|days|time|scare|moment)\b)|\bmight (?:have to )?shut down\b|\blooks? back\b|\bopens up\b|\bin conversation\b|\binterview\b|\bon (?:his|her|their|why|how) (?:he|she|they|the)\b|\bbreadwinner\b"),
    (3, "interview", r"\b(?:ceo|founder|co-founder|chairman|md)\b.{0,40}\b(?:says|said|explains|shares|reveals|advice|believes|thinks)\b"),
    (1, "layoffs", rf"\blay(?:s|ing)?[- ]?offs?\b|\blaid off\b|\b(?:job|staff) (?:cuts|losses)\b|\bretrench\w*|\b(?:cut|cuts|cutting|axe[sd]?|axing|slash\w*|fires?|firing|sack\w*|eliminat\w*|shed\w*|let go(?: of)?|trim\w*)\s+{_gap(5)}{_STAFF}\b(?! (?:tariff|tax|rate))"),
    (1, "ipo", r"\bipos?\b|\binitial public offering|\b(?:goes|going|go) public\b|\bdrhp\b|\bstock market (?:debut|listing)\b|\b(?:mulls?|plans?|eyes|considers?|weighs?|explores?) (?:\w+ ){0,3}(?:share sale|listing)\b"),
    (1, "shutdown", rf"(?<!might )(?<!have to )(?<!near )\b(?:shut|shuts|shutting) (?:down|shop|its|\d)|\bshutter\w*|\bshutdown of (?:its|the)\b|\b(?:suspend|halt|stop|end|ceas|discontinu|paus|scrap|axe|ax)(?:s|es|ed|ing|ped|ping|e)?\s+{_gap(4)}(?:operations?|deliver(?:y|ies)|services?|production|business)\b|"
                    r"\b(?:winds?|winding|wound) (?:down|up)\b|\b(?:pulls?|pulling|pulled) out of\b|\b(?:exits?|exiting|quits?|leaves?|leaving) (?!widen|for|to )(?:the )?(?:\w+ ){0,2}(?:market|business|segment|country|india|uk|us|china|europe)\b|"
                    r"\bbankrupt\w*|\binsolven\w*|\bto close (?:\w+ ){0,3}(?:stores?|outlets?|offices?|branches|plants?)|\bclos(?:es|ing) (?:\w+ ){0,3}(?:stores|outlets|offices|branches|plants)|\bchapter 11\b"),
    (1, "takeover", rf"\btakeovers?\b|\bbuy-?outs?\b|\bmerg(?:er|ers|es|ed|ing)\b|\bacqui(?:res?|red|ring)\b(?! (?:\w+ ){{0,3}}(?:domain|skill|customer|user|land|licen))|(?<!customer )(?<!user )\bacquisitions?\b(?! cost)|"
                    rf"\b(?:buys?|bought|picks? up|takes?|hikes?|raises?)\s+{_gap(4)}stakes?\b|\b(?:reject\w*|revis\w*|sweeten\w*|improv\w*|weigh\w*|mull\w*|bid)\s+{_gap(6)}(?:bids?|offers?|proposals?)\b(?=.*(?:per share|{_MONEY}))|\brejects? .{{0,60}}\bbid\b|\bbid (?:for|to buy|from)\b|\bto be (?:bought|sold|acquired)\b|\bto buy (?-i:[A-Z])[\w&]+(?: [\w&]+){{0,2}} (?:for|in) "),
    (1, "price_up", r"\b(?:lifts?|rising|higher|soaring|surging|driv\w+ up|push\w* up|spik\w+) (?:[\w-]+ ){0,3}(?:freight|shipping|fuel|input|logistics|energy) (?:rates?|costs?|prices?)\b"),
    (1, "shutdown", r"\bdiscontinu(?:es|ed|ing)\b|\bto (?:shut|wind) down\b"),
    (1, "price_up", rf"\b(?:prices?|fares?|premiums?|bills?) (?:[\w-]+ ){{0,2}}(?:soar\w*|surg\w*|jump\w*|spik\w*|climb\w*|shoot up|going up)\b"),
    (1, "price", r"\bsets? (?:[\w-]+ ){0,3}(?:prices|rates|premiums)\b|\bshapes? (?:[\w-]+ ){0,4}prices?\b|\bprices? today\b"),
    (1, "price_down", r"[₹$€£]\s?\d[\d,]* off\b"),
    (1, "guide", r"\bprice list\b|\bunder [₹$€£]\s?\d[\d,]*$"),
    (1, "takeover", r"\btak(?:es?|ing) over (?!as\b|from\b)(?:(?-i:[A-Z])[\w'’]+|the) "),
    (1, "demand_up", r"\bmarket (?:may|could|will|is racing|is heading)\b.{0,40}\b(?:reach|touch|cross|towards?|double|triple)\b"),
    (2, "shares", r"\brall(?:y|ies|ied)\b(?=.*(?:%|high|upside|behind))|\brecord high\b(?=.*\b(?:brokerages?|charts?|stock|shares|day)\b)|\bshare (?:repurchase|buyback)\b|\bbuyback\b|\bbeaten by benchmark\b|\bstocks? in focus\b"),
    (2, "ipo", r"\blists? at\b(?=.*\b(?:premium|discount)\b)|\bshares list\b"),
    (2, "leadership", r"\bdeparts?\b|\bappointments? and exits\b|\belevate(?:s|d) .{1,40} (?:to|as) \b|\bnames? (?:new )?(?:[\w-]+ ){0,3}(?:trustee|board member|chair\w*)\b|\btakes the (?:wheel|helm|reins)\b|\bnew chairman\b"),
    (2, "funding", r"\bfunding (?:report|landscape|capital)\b|\bbillion (?:in )?funding\b|\binvestment landscape\b|\binvest(?:s|ing)? (?:usd|rs|[₹$€£])\s?\d"),
    (2, "penalty", r"\blicen[cs]e cancellation\b|\bcompliance failure\b|\bclaim rejected\b|\bcase against\b"),
    (2, "rule", r"\brevok\w+ (?:[\w-]+ ){0,3}(?:standards?|rules?|norms|visas?)\b|\brule may\b|\bmay review\b.*\brules\b|\brollout decision\b|\bnet-metering\b"),
    (2, "expansion", r"\bset(?:s|ting)? up (?:[\w-]+ ){0,4}(?:subsidiary|arm|unit|business)\b|\bfor (?:[\w'’]+ )?tier-?\s?[23]\b"),
    (2, "launch", r"\blets? (?:you|users|customers|buyers|people)\b|\brevives?\b(?=.*\b(?:new|with|brand\w*)\b)|\bcomes? to (?:android|ios|india|the uk|the us)\b"),
    (2, "results_up", r"\bovertak\w+\b|\bcloses in on\b|\bgain(?:s|ing) (?:traction|market share)\b|\bgain traction\b"),
    (1, "rates", r"\b(?:repo|interest|lending|mortgage|policy) rates?\b|\brate (?:hike|cut|decision)s?\b|\bmonetary policy\b|\bmpc (?:meet|meeting|decision)\b"),
    (1, "approval", r"\bauthori[sz]es? .{1,60} (?:as|to)\b|\b(?:gets?|receives?|secures?|wins?|obtains?|bags?|grants?) (?:[\w'’-]+ ){0,4}(?:approval|licen[cs]e|authori[sz]ation|clearance|nod|green light)\b|\b(?:in-principle|final) (?:approval|authori[sz]ation|nod)\b|\b(?:approved|licen[cs]ed|authori[sz]ed) (?:as|to operate|by (?:the )?(?:rbi|sebi|fda|irdai|fca|regulator))\b"),
    (2, "shortage", r"\bshortages?\b|\b(?:supply|chip|energy|labour|labor|credit|fuel) (?:crunch|crisis|squeeze|disruptions?)\b|\bcrunch\b|\brunning out of\b|\bout of stock\b"),
    (2, "price_up", r"\brising (?:[\w-]+ ){0,2}(?:prices?|costs?|premiums?|fees|bills)\b|\bprices? (?:[\w-]+ ){0,2}(?:stay\w*|remain\w*|keep\w*) (?:high|elevated|rising)\b|\bprices? (?:[\w-]+ ){0,3}doubl\w*|\binflation\b(?!.*\b(?:eas\w+|cool\w*|falls?|slow\w*)\b)|\bpremiums? (?:increase|rise|hike)\w*|\bcosts? (?:[\w-]+ ){0,2}(?:rising|going up|soaring)\b"),
    (1, "trouble", r"\bdefault(?:s|ed)? on\b|\bloan default\b|\b(?:company|firm)'?s? default\b|\bcash crunch\b|\bjunk rating\b|\bcredit rating\b(?=.*\b(?:cut|low|down)\w*)|\bunpaid (?:dues|salar\w+|wages)\b|\bburn(?:s|ing) (?:through )?cash\b|\bcash burn\b|\bprofit wall\b"),
    (1, "leadership", r"\b(?:appoints?|appointed|names?|named|hires?|hired|elevates?|promotes?|picks?|ropes in|onboards?)\s+" + _gap(6) + r"(?:ceo|cto|cfo|coo|cmo|cpo|chro|chief|president|chairman|chair|chairperson|head|director|vice president|vp|md|leader)\b|"
                      r"\b(?:ceo|cto|cfo|coo|chief \w+ officer|co-?founder|president|chairman|managing director)\b[^.;:|]{0,40}\b(?:steps? down|resign\w*|quits?|exits?|leaves|to leave|departs?|replaced|ousted|retire\w*)\b|\btakes? charge as\b|\btakes over as\b|\bnew (?:ceo|cto|cfo|coo|cmo|chief \w+ officer|managing director)\b|\b(?:steps? down|resign\w*) as\b|\bjoins? \S+(?: \S+)? as\b|\bleadership (?:change|shake-?up|transition)\b"),
    (1, "price_up", rf"\b(?:rais(?:e|es|ed|ing)|hik(?:e|es|ed|ing)|increas(?:e|es|ed|ing)|jacks? up|puts? up|bumps?)\s+(?!target){_gap(4)}(?<!target ){_FEE}(?!\s+(?:target|requirement|competitive))\b|\b{_FEE}\s+(?:hikes?|increases?|rises?|rose|to rise|go(?:es)? up|going up|jump|surcharge)\b|\b(?:freight|shipping|tanker|fuel|petrol|diesel|input|raw material|energy|container|logistics|delivery|living)\b[\w -]{{0,25}}\b(?:rates?|costs?|prices?)\b[^.;|]{{0,25}}?\b(?:hikes?|{_UP}|more than double\w*|spike\w*|spiked)\b|\bdriv\w+ up (?:\w+ ){{0,2}}(?:costs?|prices?)\b|\b(?:more expensive|costlier|dearer)\b|\b(?:to|will|may|could) cost more\b"),
    (1, "price", rf"\bto charge\b|\bstarts? charging\b|\bnew (?:pricing|price|fee|fees|subscription)\b|\b{_FEE} (?:change|update|overhaul|revision|revised)s?\b"),
    (1, "price_down", rf"(?<!interest )\b(?:cut|cuts|cutting|slash\w*|lower(?:s|ed|ing)?|reduc(?:e|es|ed|ing)|drop(?:s|ped|ping)|waiv(?:e|es|ed|ing)|scraps?|removes?)\s+{_gap(4)}(?<!interest ){_FEE}\b|\b{_FEE}\s+(?:cuts?|drops?|reductions?|waivers?|slashed|falls?|fell)\b|\bprice war\b"),
    (3, "price_down", r"\bcheaper\b|\b(?:up to )?\d+% off\b(?! (?:its|their|from|the))|\bdiscounts?\b|\bdiscounted\b|\bzero brokerage\b|\bfree (?:delivery|shipping|plan|tier|trial)\b|\b(?:best|top|all) (?:[\w-]+ ){0,4}deals\b|\b(?:cyber|travel|prime|black|boxing) (?:week|tuesday|day)\b|\bflash sale\b|\bclearance\b|\bblack friday\b|\bcyber monday\b|\b(?:big|best|festive|season|end of season|christmas) (?:sale|deals?)\b|\bdeals?\b(?=.*\b(?:off|save|under|live)\b)"),
    (1, "funding", rf"\brais(?:e|es|ed|ing)\s+{_gap(4)}(?:{_MONEY}|funds?|funding|capital|equity|debt|series|seed)|\b(?:funding|seed|financing|investment) round\b|\bseries [a-h]\b(?! \d)|\b(?:secur|bag|land|clos|get|receiv|attract|net)(?:es|s|ed|ged|ted)?\s+{_gap(3)}{_MONEY}\s*{_gap(4)}(?:funding|investment|round|backing|loan|debt|financing|from)|"
                   rf"\b(?:invests?|invested|infuses?|pumps?)\s+{_gap(3)}{_MONEY}|\bvalued at\b|\bvaluation\b|\bbacked by\b"),
    (1, "outage", r"\boutages?\b|\bdata (?:breach|leak)\w*|\bbreach(?:es|ed)?\b(?! of (?:contract|rule))|\bhack(?:ed|ers|ing)\b|\bcyber-?attack\w*|\bransomware\b|\b(?:app|site|website|server|servers|service|services|platform|users?)\b[^.;|]{0,25}\b(?:is down|are down|goes down|went down|crash\w*|glitch\w*)\b|"
                  r"\bglitch(?:es)?\b|\bvulnerabilit(?:y|ies)\b|\btechnical (?:crisis|failure|issue|snag|glitch)\w*|\bproduct recall\b|\brecalls? (?:over |about |nearly |around |more than |up to )?\d|\brecall of\b|\brecalls\b(?=.* (?:over|due to) )|\bprivacy (?:concern|issue|row|fear|violation)\w*|\blogs (?:\w+-?\w* ){0,3}names\b|\bspying\b|\bdecompiled\b|\bdata (?:at risk|mining|collection)\b|\bcatch(?:es)? fire\b|\bcaught fire\b"),
    (2, "penalty", rf"\bfin(?:e|es|ed)\b(?= (?:of|on|for|over|by|{_MONEY}|\w+))(?! (?:print|dining|jewel|art|line|for solo))|\bpenal(?:ty|ties|ised|ized)\b|\barbitration\b|\bloses? (?:\w+ ){{0,3}}licen[cs]e\b|\blicen[cs]es? (?:suspended|cancelled|canceled|revoked)|\b(?:suspend|cancel|revok)\w* (?:the )?(?:\w+ ){{0,4}}licen[cs]es?\b|\blawsuits?\b|\bsu(?:es|ed|ing)\b|\bclass action\b|"
                   r"\b(?:high|supreme|district|federal|consumer|appeals?) court\b(?!.*\b(?:label|standard|direction|guideline)\w*)|\b(?:SC|HC)\b (?=(?:orders?|directs?|wants?|asks?|gives?|rejects?))|\bconsumer court\b|\bcourt (?:orders?|rules|rejects?|dismiss\w*|asks?|case)\b|\btribunal\b|\blegal (?:action|battle|notice|proceedings)\b|\bprobe[sd]?\b|\binvestigat\w+\b|\braid(?:s|ed)?\b|\bcrackdown\b|\b(?:inspection|safety|testing|test|raids?) drive\b|\bdrive to (?:test|check|inspect)\b|\bshow[- ]cause\b|\barrest\w*\b|\bbanned\b|\bantitrust\b|\b(?:directed|ordered|told) to (?:pay|refund|compensate|return|stop|remove|close)\b|\bconsumer (?:forum|commission)\b|\bwatchdog\b"),
    (2, "rule", r"\b(?:new|stricter|tighter|tough(?:er)?|draft|final|proposed|updated|revised|latest|visa|immigration|family|labelling|safety|tax|privacy|data)(?: \w+){0,2} (?:rules?|laws?|regulations?|norms?|guidelines?|requirements?|directives?|code)\b|\brules? (?:change|kick|take effect|for|on|that)\w*|\b(?:rule|policy|law|regulatory|visa) changes?\b|"
                r"\b(?:tighten|eas|relax|toughen|overhaul|impos|mandat|notif|amend|extend|introduc)(?:s|es|ed|ing|e|ies|ied)?\s+" + _gap(6) + r"(?:rules?|norms?|laws?|regulations?|visas?|requirements?|guidelines?|curbs?|standards?|logo|labels?|labell?ing|deadline|kyc|compliance)\b|"
                r"\b(?:rais|lift|lower|cut|cap)(?:es|s|ed|ing|ped)\s+" + _gap(5) + r"(?:requirement|threshold|limits?|cap|bar)s?\b|\bmandat(?:es|ed|ory|e)\b|\brequir(?:es|ed) (?:\w+ ){0,3}(?:standards?|labell?ing|licen[cs]e|disclosure|registration|to)\b|\b(?:issues?|sets?) (?:\w+ ){0,2}(?:directions?|directives?|guidelines?|norms|rules)\b|\bcurbs?\b|"
                r"\bregulat(?:ions?|ors?|ory (?:approval|change|framework|clearance|crack\w*|norms|sandbox))\b|\bcompliance (?:deadline|rule|requirement|norm)s?\b|\bbans?\b(?! on (?:himself|herself))|\b(?:gst|vat|tax|tariff|duty|customs duty|subsid(?:y|ies)) (?:on|hike|cut|rate|change|reform|relief|exemption|scheme)\w*|\btariffs?\b|\bgovernment (?:to|plans|proposes|approves|scheme|policy)\b|\bcabinet (?:approves?|clears?)\b|\blegislation\b|\bbill\b(?= (?:to|on|that|passes|seeks|would|aims))|\bfront-of-pack\w*\b|\bguidelines\b|\bpermit rules\b|\brules\b(?=.*\b(?:20\d\d|changes?|explained|from)\b)|\brule\b(?=.*\b(?:prepare|impact|could|proposed|comment)\w*)|\bproposes? (?=.*\b(?:norms?|rules?|limits?|bar|cap|law)\b)|\bvisa (?:rules|requirement|policy|cap|limit)s?\b"),
    (2, "results_up", rf"\b(?:revenues?|profits?|turnover|ebitda|earnings|net income|sales|deliveries|gmv|income)\b(?!\s+loss)(?:\s+[\w'’&.,%₹$€£-]+){{0,6}}?\s+{_UP}\b|\b{_UP}\s+{_gap(4)}(?:revenues?|profits?|turnover|ebitda|earnings|sales|deliveries|gmv|net income)\b|\b(?:turns?|turned|becomes?) (?:\w+ )?(?:profitable|positive)\b|\bfirst (?:\w+ )?profit\b|\bnarrow(?:s|ed) (?:its )?(?:net )?loss(?:es)?\b|\bloss(?:es)? narrow\w*|\bbeats? (?:\w+ ){{0,2}}(?:estimates|expectations|forecasts?)|\bnet (?:client|user|customer) additions?\b"),
    (2, "results_down", rf"\b(?:revenues?|profits?|turnover|ebitda|earnings|net income|sales|deliveries|gmv)\b(?:\s+[\w'’&.,%₹$€£-]+){{0,6}}?\s+{_DOWN}\b|\bloss(?:es)? (?:widen|deepen|mount|swell|grow|jump|rise|surge)\w*|\bwiden(?:s|ed|ing)? (?:\w+ ){{0,2}}loss(?:es)?\b|\b(?:posts?|reports?) (?:a )?(?:\w+ ){{0,2}}loss\b|\bmiss(?:es|ed)? (?:\w+ ){{0,2}}(?:estimates|expectations|forecasts?)|\brevenue loss(?:es)?\b|\bprofit warning\b|\bcuts? (?:\w+ ){{0,3}}(?:guidance|forecast|outlook)\b"),
    (2, "results", r"\b(?:q[1-4]|quarterly|annual|full[- ]year|half[- ]year|first[- ]half|(?:first|second|third|fourth)[- ]quarter|fy ?'?\d\d(?:\d\d)?)\b(?=.*\b(?:results?|revenue|profit|loss|earnings|update|sales|report)\b)|\bearnings (?:call|report|preview)\b|\b(?:results?|revenue|profit|loss|earnings)\b(?=.*\b(?:q[1-4]|fy ?'?\d\d))|\bebitda\b"),
    (2, "shares", rf"\bshare price\b|\b(?:shares|stocks?|scrip)\b(?:\s+[\w'’&.,%₹$€£-]+){{0,5}}?\s+(?:{_UP}|{_DOWN}|rall\w+|extend\w*|hit|trad\w+|chang\w+ hands|outperform\w*|underperform\w*)\b|\b52-week (?:high|low)\b|\btarget price\b|\bprice target\b|₹?\s?\d+ target\b|\b(?:down|up)grade[sd]? (?:to|by|from|of|shares?)\b|\blatest (?:down|up)grade\b|\bblock deal\b|\bpre-open block\b|\bstocks? to (?:buy|watch)\b|\bmultibagger\b|\b(?:sensex|nifty|asx|ftse|nasdaq|dow jones)\b(?! ?:)|\bmarket cap\b|\bmarket stocks\b|\b(?:insurance|stock|brokerage|banking) picks?\b|\bshareholders?\b|\bstake in\b.*\bshares\b"),
    (2, "price_up", r"\bcosts? (?:rise|rises|surge|soar|climb|jump)\w*\b"),
    (2, "campaign", r"\b(?:ad|advertising|marketing|brand|print|tv|digital|festive|awareness) (?:campaign|film|spot|ads?)\b|\bnew campaign\b|\bnew face\b|\bfriend of the brand\b|\bbrand film\b|\bbrand ambassador\b|\bcampaign (?:featuring|with|by|for)\b|\bsponsor(?:s|ed|ship)\b|\brebrand\w*\b|\bcommercial\b(?= (?:featur|star))|\bprint advertis\w*|\bchooses print\b"),
    (2, "partnership", r"\bpartner(?:s|ed|ing|ship|ships)\b|\btie[sd]?[- ]?ups?\b|\bteam(?:s|ed|ing)? up\b|\bcollaborat\w+|\bcollab\b|\bjoint venture\b|\bmou\b|\bstrategic (?:alliance|agreement|pact)\b|\bjoins? (?:hands|forces)\b|\bsigns? (?:\w+ ){0,3}(?:deal|agreement|pact|contract)\b(?! to acquire)|\bintegrat(?:es|ed|ion) with\b|\b(?:official|exclusive|strategic|mile|go-to|technology|banking|payments?|logistics|title) (?:[\w-]+ ){0,3}partner\b"),
    (2, "launch", r"\brelaunch\w*|\b(?:goes|went|going) live\b|\bbring back\b|\blaunch(?:es|ed|ing)?\b(?! (?:[\w-]+ ){0,3}(?:probe|investigation|ipo|legal|attack|appeal|search|drive|crackdown|bid|inquiry))|\bunveil\w*|\bintroduc(?:es|ed|ing)\b(?!.{0,40}\b(?:rules?|norms|guidelines|regulations?|bill|tax|logo|label)\b)|\broll(?:s|ed|ing)? out\b(?! (?:the )?red carpet)(?!.{0,40}\b(?:rules?|norms|guidelines|label\w*|standards|policy)\b)|\bdebuts?\b|\breleas(?:es|ed|ing)\b(?!.{0,40}\b(?:rules?|norms|guidelines|regulations?)\b)(?! (?:report|results|statement|data))|\bnow (?:available|live|open)\b|\bis (?:now )?live on\b|\bpre-?orders?\b|"
                  r"\bnew (?:\w+[- ]){0,2}(?:feature|features|app|service|product|products|range|collection|model|models|tool|tools|scooter|version|platform|plan|plans|line|card|device|programme|program)\b|\badds? (?:\w+ ){0,3}(?:feature|support|option|tool)s?\b|\bdelivered in minutes\b|\bbrings? (?:\w+ ){1,6}to\b|\bstarts? (?:selling|offering|accepting|delivering)\b|\brevamp\w*"),
    (2, "expansion", rf"\bexpan(?:ds?|ded|ding|sion)\b|\benters?\b(?= (?:the )?(?:[\w-]+ ){{0,3}}(?:market|segment|space|business|india|us|uk|europe|city|cities|category))(?!.{{0,30}}\b(?:phase|era|stage|race)\b)|\bopens?\b(?= (?:\w+[- ]?){{0,6}}(?:stores?|office|campus|cent(?:re|er)s?|outlets?|factory|plant|facility|branch|showroom|warehouse|hub|clinic|gym|studio|flagship))|\bnew (?:\w+ ){{0,2}}(?:store|office|campus|cent(?:re|er)|outlet|factory|plant|facility|warehouse|hub|showroom)s?\b|"
                     rf"\b(?:to|in|across|over) (?:over |more than )?\d+ (?:more |new )?(?:cities|countries|stores|towns|markets)\b|\bto invest\b|\bcommits? to (?:[\w-]+ ){0,3}(?:manufactur\w+|entry|build|open)\b|\bsets? up\b(?= (?:\w+ ){{0,4}}(?:plant|unit|office|factory|cent(?:re|er)|hub))|\bto (?:add|open|hire) \d|\bhiring (?:spree|drive|push)\b|\bto hire\b"),
    (3, "rule", r"\bcompliance\b|\b(?:dpdp|gdpr|data protection) (?:act|law|rules?)?\b|\bnew .{0,30}standards\b|\bquality control orders?\b|\bregulation\b|\btrade (?:deal|pact|agreement)s?\b|\bftas?\b|\b(?:key|tax|policy|market|labour|labor) reforms?\b|\bpolicy (?:stability|change|shift|push)\b|\b(?:industrial|education|textile|trade|national) policy\b|\breforms?\b"),
    (3, "award", r"\bawards?\b|\bhonou?r(?:s|ed)\b|\bwins? (?:\w+ ){0,5}(?:award|prize|title|recognition)\b|\bbags? (?:[\w-]+ ){0,4}(?:lions?|bronze|silver|gold|award|honou?rs?)\b|\branked\b|\bnamed (?:\w+ ){0,3}(?:best|top|among)\b|\b(?:emerges|recognised|recognized) as\b|\bcertified\b"),
    (3, "demand_down", rf"\b\d[\d.]*(?:%| per ?cent| percent) (?:fewer|less|lower|decline|drop|fall)\b|\b{_DOWN}\s+{_gap(3)}(?:\d[\d.,]*\s?%|\d[\d.]* per ?cent)|\b(?:demand|growth|spending|applications?|enrol\w*|admissions?|footfall|shipments?|grants?|bookings?|traffic|consumption|market|sector|activity|output|economy|pmi|gdp|production|funding|numbers?|sentiment|popularity|share|imports?|exports?)\b(?:\s+[\w'’&.,%-]+){{0,4}}?\s+{_DOWN}\b|\bextinct\w*|\bvanish\w*|\bdisappear\w*|\blosing (?:its )?(?:some of its )?(?:pull|appeal|shine|steam|ground)\b|\bslowdown\b|\b(?:sharp|big|steep|major) (?:reduction|drop|fall|decline)\b|\bfewer (?:\w+ ){{0,3}}(?:students|customers|users|buyers|people|shoppers|patients)\b"),
    (3, "demand_up", rf"\b\d[\d.]*(?:%| per ?cent| percent) (?:more|higher|growth|rise|jump|surge|increase)\b|\b{_UP}\s+{_gap(3)}(?:\d[\d.,]*\s?%|\d[\d.]* per ?cent)|\b(?:demand|growth|spending|applications?|enrol\w*|admissions?|footfall|shipments?|bookings?|traffic|consumption|market|sector|industry|activity|output|economy|pmi|gdp|production|registrations?|numbers?|popularity|adoption|participation|imports?|exports?)\b(?:\s+[\w'’&.,%-]+){{0,4}}?\s+(?:{_UP}|poised|set to|to (?:reach|hit|cross|touch|grow|double|surpass))\b|\bmarket (?:size|to reach|worth|outlook|forecast)\b|\bcagr\b|\bseven-fold\b|\b\w+-fold (?:growth|rise|increase)\b|\bbooming\b"),
    (3, "opinion", r"\bmust\b|\bshould\b(?! you)|\blessons? (?:from|for)\b|\bcan learn from\b|\bcannot be\b|\bthe case for\b|\bnext chapter\b|\bmissing the\b|^opinion\b"),
    (4, "opinion", r"^why\b|^how .{0,60}\b(?:is|are|can|could|will)\b|\bfuture of\b|\bon the cusp\b|\bwhat to expect\b|\bcould be\b|\?$"),
    (3, "study", r"\btrends?\b(?= (?:in|that|for|of|report)|:|$)|\breveals? .{0,40}\bmost\b|\bround-?up\b|\b\d[\d.]*(?:%| per ?cent) of\b|\b(?:survey|study|research|report|poll|data|analysis|index)\b(?= (?:finds?|found|shows?|says?|reveals?|suggests?|by|from))|\b(?:finds?|reveals?|shows?|says?|according to) (?:a |the |new |latest )*(?:\w+ )?(?:survey|study|research|report|poll|data|analysis)\b|:\s*(?:report|study|survey|research)$|\bfinds (?:survey|study|research)|(?<!gta )\b\d+ (?:in|out of) (?:\d+|two|three|five|ten)\b(?! (?:minutes?|days?|hours?|cities|weeks?|months?|years?|major))|\bmarket share\b|\bmarket (?:report|trends|analysis|study|research)\b"),
    (3, "complaint", r"\bcomplain\w*|\bscams?\b|\bfraud\w*|\bcheat\w*|\bbacklash\b|\boutrage\w*|\bslams?\b|\bcriticis\w*|\bcriticiz\w*|\bcriticism\b|\ballegations?\b|\balleg(?:es|ed|edly)\b|\baccus(?:es|ed|ations?)\b|\bunhappy\b|\bangry\b|\bfrustrat\w*|\bworst\b|\bterrible\b|\bbad experience\b|\bnot working\b|\brefunds?\b|\bmisled\b|\bmislead\w*|\bdelay(?:s|ed)\b|\bprotests?\b|\bboycott\w*|\bstrikes?\b|\b(?:wo)?man claims\b|\bcustomers? (?:claims?|says?|shares?|finds?)\b|\bviral (?:post|video)\b|\bjunk\b"),
    (3, "comparison", r"\bvs\.?\b|\bversus\b|\bwhich (?:\w+[- ]){0,5}(?:wins|is (?:better|best|right|cheaper)|should you)\b|\bcompared\b|\balternatives? to\b|\bcomparison\b"),
    (3, "shift", r"\b(?:reset|new phase|new era|turning point|shake-?up|reshap\w+|transform(?:s|ing|ation)|(?:is|are) changing|shift(?:s|ing)? (?:to|towards?|from|away)|consolidation|recalibrat\w+|rethink\w*|pivot to|disrupt\w*|revolution)\b"),
    (3, "plans", r"\b(?:targets?|aims? (?:to|for)|eyes|plans? (?:to|for)|bets? (?:big )?on|sets? (?:its )?sights|looks? to|wants? to|outlines|roadmap|\b20\d\d outlook|to focus on|shifts? focus|pivots?|doubles down)\b"),
    (3, "technology", r"(?<![.\w])(?:ai|genai|artificial intelligence|machine learning|chatgpt|llms?|automation|automated|robots?|robotics|drones?|blockchain|chatbots?|agentic|ai-powered|quantum)\b"),
]
_RX = [(tier, name, re.compile(rx, re.I)) for tier, name, rx in _RULES]

_DIRECTION = {way: [rx for _, name, rx in _RX if name == way] for way in ("results_up", "results_down")}

_ASK = re.compile(r"\b(?:please|pls|plz|kindly|wish|should (?:have|add|be|give|provide|allow)|would (?:love|like|be (?:better|nice|great))|could be better|need(?:s|ed)? (?:to|a|an|more|some)|add (?:a|an|the|more|some)|"
                  r"missing|lack(?:s|ing)?|no option|request|suggest\w*|redesign|improve\w*|bring back|only (?:issue|problem|complaint|thing))\b", re.I)
_BAD = re.compile(r"\b(?:worst|bad|poor|pathetic|terrible|horrible|useless|scam|fraud|cheat\w*|waste|not working|doesn'?t work|crash\w*|bug\w*|slow|stuck|error|charges|expensive|hidden|unresponsive|disappoint\w*|never|refund|"
                  r"annoying|issue|problem|unable|can'?t|won'?t|failed|fails|down|late|delay\w*)\b", re.I)


# What a review is about. The first match in the title wins, then the text.
_THEMES = [
    ("refunds", r"\brefund\w*|\bmoney back\b|\bcash ?back\b"),
    ("claims", r"\bclaims?\b(?= |$)(?!ed)"),
    ("payments", r"\bpayments?\b(?! completed)|\bdebited\b|\bcharged\b|\bbilling\b|\bwallet\b|\bdeduct\w*"),
    ("returns and exchanges", r"\breturns?\b(?! to)|\bexchange\b|\breplacement\b"),
    ("delivery", r"\bdeliver\w*|\bcourier\b|\bparcel\b|\bshipping\b|\bnot received\b|\blate\b"),
    ("customer support", r"\bcustomer (?:care|support|service)\b|\bsupport (?:team|is|was|issue|very)\b|\bpoor support\b|\bhelpline\b|\bcall cent(?:re|er)\b|\bno (?:response|reply)\b"),
    ("app problems", r"\bcrash\w*|\bbug\w*|\bglitch\w*|\bfreez\w*|\bfroze\b|\blag\w*|\bnot (?:working|loading|opening)\b|\blog ?in\b|\bsign(?:ing)? in\b|\botp\b|\bslow\b|\berror\b|\bupdate\b"),
    ("price", r"\bprice\w*|\bexpensive\b|\bcostly\b|\bcharges\b|\bfees?\b|\bcheap\w*|\bsubscription\b|\bbrokerage\b|\b(?:great|good|best|fake|no) offers\b|\bdiscounts?\b|\bcoupons?\b"),
    ("quality", r"\bquality\b|\bfake\b|\bdefective\b|\bstale\b|\bdamaged (?:product|item|goods)\b|\bwrong (?:item|product|size)\b"),
    ("ease of use", r"\beasy\b|\bsimple\b|\buser[- ]friendly\b|\binterface\b|\bui\b|\bux\b|\bdesign\b|\bredesign\b|\bnavigat\w*|\bconfus\w*|\bunintui\w*"),
]
_THEME_RX = [(name, re.compile(rx, re.I)) for name, rx in _THEMES]


_NEVER_PRAISED = {"refunds", "app problems", "claims"}  # "It was free, I think it glitched" does not praise the glitch
_PLAIN = {"refunds", "app problems", "claims"}  # said once is enough; words like "support" or "price" also appear in passing


def review_theme(title: str, text: str) -> str:
    """The theme of the title; else the one the text comes back to. One passing word is not a theme."""
    head = title[2:] if title.startswith("★") else title
    happy = title[1:2] in ("4", "5") and review_event(title, text) == "praise"
    themes = [(name, rx) for name, rx in _THEME_RX if not (happy and name in _NEVER_PRAISED)]
    hits = [(m.start(), name) for name, rx in themes if (m := rx.search(head))]
    if hits:
        return min(hits)[1]
    counts = sorted(((len(rx.findall(text or "")), name) for name, rx in themes), reverse=True)
    (most, name), (second, _) = counts[0], counts[1]
    return name if most > second and (most >= 2 or name in _PLAIN) else ""


def review_event(title: str, text: str, sentiment: float = 0.0) -> str:
    """Reviews: the stars say how happy the customer is, the words say whether they ask for something."""
    stars = int(title[1]) if len(title) > 1 and title[1].isdigit() else 0
    body = f"{title[2:].strip(' —-')} {text or ''}"
    if stars in (1, 2):
        return "complaint"
    if _ASK.search(body):
        return "request"
    if stars == 3:
        return "complaint" if _BAD.search(body) or sentiment < -0.05 else "request"
    if stars in (4, 5):
        return "request" if _BAD.search(body) and sentiment < 0.3 else "praise"
    return "other"


# Said in passing in almost every article ("the sector continues to expand"), so they count only in a headline.
_HEADLINE_ONLY = {"guide", "takeover", "ipo", "shortage", "rates", "expansion", "comparison", "results", "shares", "award", "interview", "campaign", "partnership", "opinion", "study"}


def first_sentence(text: str) -> str:
    return re.split(r"(?<=[a-z0-9)%][.!?])\s+(?=[A-Z\"“‘'])", (text or "").strip())[0][:320]


def _pick(text: str) -> tuple[str, int, re.Match | None]:
    best: tuple[int, int, str, re.Match] | None = None
    for tier, name, rx in _RX:
        m = rx.search(text)
        if m and (best is None or (tier, m.start()) < best[:2]):
            best = (tier, m.start(), name, m)
    return (best[2], best[0], best[3]) if best else ("other", 9, None)


def by_rule(title: str, text: str = "", sentiment: float = 0.0) -> dict:
    """What the rules alone say; "other" when none fits."""
    title, text = (title or "").strip(), (text or "").strip()
    if title.startswith("★"):
        event = review_event(title, text, sentiment)
        return {"event": event, "topic": EVENTS[event][0], "impact": EVENTS[event][1], "where": "headline", "phrase": title[:2], "at": 0}
    for start, event in (("Comment on:", "discussion"), ("Show HN:", "discussion"), ("Ask HN:", "discussion"), ("Page changed:", "webpage")):
        if title.startswith(start):
            return {"event": event, "topic": EVENTS[event][0], "impact": EVENTS[event][1], "where": "headline", "phrase": start, "at": 0}
    event, tier, m = _pick(title)
    where = "headline"
    if tier >= 3 and text:  # the headline is vague: the first sentence may say what happened
        e2, t2, m2 = _pick(first_sentence(text))
        if t2 < tier and e2 not in _HEADLINE_ONLY and (t2 <= 2 or e2.startswith("demand")) and (m is None or tier == 4 and t2 == 1):
            event, tier, m, where = e2, t2, m2, "text"
    if event.startswith("results") and where == "headline":
        ways = [e for e, rules in _DIRECTION.items() if any(r.search(title) for r in rules)]
        event = ways[0] if len(ways) == 1 else "results"  # "profit falls 65%, revenue up 28%" is neither good nor bad
    if m is None:
        where = "none"
    return {"event": event, "topic": EVENTS[event][0], "impact": EVENTS[event][1], "where": where, "phrase": m.group(0) if m else "",
            "at": m.start() if m else 0, "vague": tier >= 4}


SURE_FAMILY = 0.6
SURE = 0.6  # below this the model keeps quiet and the note says that we could not tell


@lru_cache(maxsize=1)
def _model() -> dict:
    f = MODELS / "event_model.npz"
    return dict(np.load(f)) if f.exists() else {}


def guess(title: str, text: str = "") -> tuple[str, float]:
    """The trained model's answer (ml_training/7_train_events.py): the event if it is sure, else the family if that is clear."""
    m = _model()
    if not m:
        return "other", 0.0
    z = embed([t for t in (title, first_sentence(text)) if t.strip()] or [""]) @ m["W"].T + m["b"]
    p = np.exp(z - z.max(1, keepdims=True))
    p = (p / p.sum(1, keepdims=True)).mean(0)
    return choose({str(k): float(v) for k, v in zip(m["labels"], p)})


def choose(p: dict[str, float]) -> tuple[str, float]:
    best = max(p, key=p.get)
    if p[best] >= SURE:
        return best, p[best]
    family = {f: sum(p.get(e, 0) for e in members) for f, members in FAMILY.items()}
    top = max(family, key=family.get)
    return (top, family[top]) if family[top] >= SURE_FAMILY else ("other", p[best])


def detect(title: str, text: str = "", sentiment: float = 0.0) -> dict:
    """-> {"event", "topic", "impact", "where": headline | text | model | none, "phrase": the words that decided it}

    Clear phrases first. When no rule fits, or only the form of the headline is known, the trained model may name the event if it is sure.
    """
    found = by_rule(title, text, sentiment)
    if found["event"] == "other" or found.get("vague"):
        event, sure = guess(title, text)
        if event != "other":
            return {"event": event, "topic": EVENTS[event][0], "impact": EVENTS[event][1], "where": "model", "phrase": "", "at": 0}
    return found


_BUYS = re.compile(r"^(?:(?!\b(?:rejects?|bid|by|takeover|offer|proposal|sells?)\b).)*?\b(?:acquires?|acquired(?! by)|to (?:acquire|buy)|buys|bought|picks? up|takes? (?:\w+ ){0,3}stake|acquisition spree|completes? (?:[\w'’]+ ){0,4}(?:acquisition|purchase))\b", re.I)


def buys_in(text: str, names: list[str]) -> bool:
    """Is the company the buyer in the first sentence ("Larsen & Toubro will acquire ...")?"""
    lead = first_sentence(text)
    return any(at >= 0 and _BUYS.search(lead[at + len(n):]) for n in names if n for at in [lead.lower().find(n.lower())])


def role(title: str, text: str, names: list[str], found: dict) -> str:
    """What part does the named company play in the event?

    doer    it is the company's own news                       "Zepto cuts 340 jobs", "fine on Blinkit"
    place   something of others is sold there                  "GTA 6 is now live on Blinkit"
    buyer   it buys another company, it is not the one being sold
    voice   it only comments on another company's shares       "ICICI Direct sees 37% more gains"
    named   it is in the story, but the news is someone else's
    """
    names_rx = "|".join(re.escape(n).replace("\\ ", r"(?:['’]s)?\s+") for n in names if n)
    if not names_rx:
        return "named"
    rx = re.compile(rf"(?<![a-z0-9])(?:{names_rx})(?![a-z0-9])", re.I)
    m = rx.search(title or "")
    if not m:  # not in the headline: is it the one that acts in the first sentence?
        lead = first_sentence(text)
        m, e = rx.search(lead), _pick(lead)
        return "doer" if m and e[2] and e[0] == found["event"] and m.start() < e[2].start() else "named"
    before, after = title[:m.start()], title[m.end():]
    if found["event"] == "takeover" and _BUYS.search(after):
        return "buyer"
    if found["event"] == "shares":
        if re.search(r"\b(?:shares?|stocks?|share price)\b", before, re.I) or re.match(r"['’s]*\s+(?:sees|says|recommends|maintains|initiates|raises|cuts|delivers|picks|upgrades|downgrades|top \d+)\b", after, re.I):
            return "voice"
    acts = any(x.start() >= m.end() for _, name, rule in _RX if name == found["event"] for x in rule.finditer(title))
    if found["event"] in _NEEDS_DOER and found["where"] == "headline" and found["at"] < m.start() and not acts:
        if found["event"] in ("launch", "campaign") and re.search(r"\b(?:on|via|through|at|with)\s+(?:the\s+)?$", before, re.I):
            return "place"
        return "named"
    return "doer"


# In "fine on Blinkit" or "new CEO of BigBasket" the company is concerned wherever its name stands. In these events it has to come first.
_NEEDS_DOER = {"ipo", "funding", "launch", "shares", "results", "results_up", "results_down", "expansion", "technology", "award", "campaign"}
