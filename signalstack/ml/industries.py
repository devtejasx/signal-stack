"""The industries the model can recognise, and what is worth watching in each.

raw    - pattern that maps an industry name used on Wikipedia/DBpedia to our industry (training labels only)
search - how people and journalists name this market; used for news searches
pain   - problems customers in this market talk about
market - developments that move the whole market
rules  - regulation to watch: worldwide, plus extra entries for India, the UK, the US and the EU
"""
from __future__ import annotations

INDUSTRIES: dict[str, dict] = {
    "software": {
        "label": "Business software", "raw": r"software|saas|cloud comput|enterprise resource|customer relationship|collaborat|productivity|analytics|big data|artificial intell|machine learn|open.source|developer tool|web hosting|computer program",
        "search": ["business software", "SaaS startups", "enterprise software"],
        "pain": ["software too expensive for small teams", "software integration problems", "switching software provider"],
        "market": ["AI agents enterprise software", "SaaS spending", "cloud software pricing", "software industry layoffs"],
        "rules": {"all": ["AI regulation", "data protection law"], "India": ["DPDP Act rules"], "EU": ["EU AI Act"]}},
    "it_services": {
        "label": "IT services", "raw": r"information technology|it service|it consult|outsourc|computer service|technology consult|systems? integrat|managed serv|business process",
        "search": ["IT services companies", "IT outsourcing", "digital transformation services"],
        "pain": ["IT project delays", "outsourcing quality problems", "finding a reliable software development partner"],
        "market": ["IT services demand", "generative AI IT services", "IT services deal wins", "tech hiring trends"],
        "rules": {"all": ["data protection law"], "India": ["DPDP Act rules"], "US": ["H-1B visa rules"]}},
    "cybersecurity": {
        "label": "Cybersecurity", "raw": r"computer security|cyber|information security|network security|antivirus|internet security",
        "search": ["cybersecurity companies", "cybersecurity market"],
        "pain": ["ransomware attack recovery", "too many security alerts", "phishing attacks on employees"],
        "market": ["cybersecurity spending", "major data breach", "AI powered cyberattacks", "cybersecurity acquisitions"],
        "rules": {"all": ["cybersecurity regulation"], "India": ["CERT-In rules"], "EU": ["NIS2 directive"]}},
    "internet": {
        "label": "Internet & social platforms", "raw": r"internet|social media|social network|online|web search|website|dating|search engine|web portal|mobile app",
        "search": ["internet companies", "consumer apps", "social media platforms"],
        "pain": ["app privacy concerns", "fake accounts and scams online", "too many ads in apps"],
        "market": ["creator economy", "digital advertising spending", "app store rules", "social media usage trends"],
        "rules": {"all": ["online safety law"], "India": ["IT Rules intermediary guidelines"], "EU": ["Digital Services Act"], "UK": ["Online Safety Act"]}},
    "ecommerce": {
        "label": "Online shopping", "raw": r"e-?commerce|electronic commerce|online shop|online retail|mail.order|marketplace|quick commerce",
        "search": ["ecommerce market", "online shopping", "quick commerce"],
        "pain": ["late delivery complaints", "online shopping refund problems", "fake products online"],
        "market": ["quick commerce growth", "online shopping demand", "ecommerce funding", "festive season online sales"],
        "rules": {"all": ["ecommerce regulation"], "India": ["Consumer Protection ecommerce rules", "ONDC"], "EU": ["Digital Markets Act"]}},
    "retail": {
        "label": "Retail stores", "raw": r"retail|supermarket|department store|grocery|convenience store|wholesale|home improvement|furniture|discount store",
        "search": ["retail chains", "retail industry", "supermarkets"],
        "pain": ["rising prices in stores", "poor customer service in stores", "products out of stock"],
        "market": ["consumer spending", "retail store openings", "retail sales data", "supermarket price war"],
        "rules": {"all": ["retail regulation"], "India": ["FDI in retail policy"]}},
    "payments_banking": {
        "label": "Banking & payments", "raw": r"bank|payment|credit card|financial technolog|fintech|lending|loan|credit union|money transfer|microfinance|cryptocurr|blockchain|bitcoin|mortgage",
        "search": ["digital payments", "digital banking", "fintech companies"],
        "pain": ["failed payment refund", "hidden bank charges", "account blocked by payment app"],
        "market": ["digital payments growth", "fintech funding", "interest rate decision", "digital lending growth"],
        "rules": {"all": ["payments regulation"], "India": ["RBI payment aggregator rules", "RBI digital lending rules"], "UK": ["FCA payments rules"], "EU": ["PSD3 regulation"], "US": ["CFPB rule"]}},
    "investing": {
        "label": "Investing & wealth", "raw": r"financial serv|finance|invest|asset manag|private equity|venture cap|stock|broker|hedge fund|wealth|securities|mutual fund|holding company|conglomerate \(finance",
        "search": ["online stock brokers", "retail investors", "wealth management"],
        "pain": ["trading app outage", "high brokerage charges", "how to choose a stock broker"],
        "market": ["retail investor participation", "stock market trading volumes", "mutual fund inflows", "IPO market"],
        "rules": {"all": ["capital markets regulation"], "India": ["SEBI rules brokers", "SEBI derivatives rules"], "US": ["SEC rule"], "UK": ["FCA investment rules"]}},
    "insurance": {
        "label": "Insurance", "raw": r"insur|reinsur|actuar",
        "search": ["insurance companies", "health insurance", "insurtech"],
        "pain": ["insurance claim rejected", "insurance premium increase", "confusing insurance policy terms"],
        "market": ["insurance premium growth", "insurtech funding", "health insurance costs"],
        "rules": {"all": ["insurance regulation"], "India": ["IRDAI rules"], "UK": ["FCA insurance rules"]}},
    "education": {
        "label": "Education", "raw": r"educat|e-?learning|school|universit|training|tutor|student|textbook|test prep|coaching",
        "search": ["edtech companies", "online learning", "higher education"],
        "pain": ["course fees too high", "online course refund problems", "finding a job after a course"],
        "market": ["edtech funding", "student enrolment trends", "online learning demand", "AI in education"],
        "rules": {"all": ["education policy", "student visa rules"], "India": ["UGC rules", "National Education Policy"]}},
    "healthcare": {
        "label": "Healthcare", "raw": r"health|medical|hospital|clinic|diagnos|dental|nurs|wellness|telemedic|eye care|veterin",
        "search": ["healthcare companies", "digital health", "hospital chains"],
        "pain": ["long waiting time for doctor appointment", "high hospital bills", "hard to get medical test results"],
        "market": ["digital health funding", "hospital expansion", "healthcare costs", "AI in healthcare"],
        "rules": {"all": ["medical device regulation", "health data privacy"], "India": ["Ayushman Bharat Digital Mission"], "US": ["FDA approval medical device"]}},
    "pharma_biotech": {
        "label": "Pharma & biotech", "raw": r"pharma|biotech|drug|vaccin|life scien|genomic|biolog",
        "search": ["pharmaceutical companies", "biotech companies"],
        "pain": ["medicine shortage", "high medicine prices", "drug side effects"],
        "market": ["drug approvals", "biotech funding", "generic drug prices", "clinical trial results"],
        "rules": {"all": ["drug approval regulation"], "India": ["CDSCO approval", "NPPA drug prices"], "US": ["FDA approval"], "EU": ["EMA approval"]}},
    "food_drink": {
        "label": "Food & drinks", "raw": r"food|beverage|drink|brew|beer|wine|distill|coffee|tea\b|dairy|meat|confection|snack|baker|chocolate|tobacco|spirits|soft drink",
        "search": ["packaged food companies", "food and beverage industry", "D2C food brands"],
        "pain": ["food quality complaints", "rising food prices", "unhealthy ingredients in packaged food"],
        "market": ["food price inflation", "D2C food brands funding", "healthy snacks demand", "consumer goods demand"],
        "rules": {"all": ["food labelling rules"], "India": ["FSSAI rules"], "US": ["FDA food rule"], "UK": ["HFSS food rules"]}},
    "restaurants": {
        "label": "Restaurants & food delivery", "raw": r"restaurant|fast food|casual din|catering|food deliver|pizza|foodservice|food service|coffeehouse|cafe",
        "search": ["restaurant chains", "food delivery apps", "quick service restaurants"],
        "pain": ["food delivery late or cold", "restaurant prices too high", "food delivery refund"],
        "market": ["food delivery growth", "restaurant expansion", "cloud kitchens", "eating out demand"],
        "rules": {"all": ["gig worker law", "food safety rules"], "India": ["FSSAI restaurant rules", "gig workers social security code"]}},
    "travel_hotels": {
        "label": "Travel & hotels", "raw": r"travel|touris|hotel|hospitality|leisure|cruise|resort|vacation|booking|ticket",
        "search": ["travel companies", "hotel chains", "online travel booking"],
        "pain": ["travel booking refund problems", "hotel cancellation charges", "hidden fees in travel booking"],
        "market": ["travel demand", "hotel occupancy", "airfare trends", "tourism arrivals"],
        "rules": {"all": ["tourist visa rules", "travel advisory"], "India": ["hotel GST rate"]}},
    "transport_logistics": {
        "label": "Transport & logistics", "raw": r"logist|transport|shipping|freight|courier|rail|bus|trucking|deliver|port\b|maritime|taxi|ride|cargo|package|supply chain|car rental|public transit|ferry|postal",
        "search": ["logistics companies", "ride hailing", "freight and shipping"],
        "pain": ["lost parcel complaints", "delivery delays", "ride cancellation by drivers"],
        "market": ["fuel prices", "freight rates", "electric delivery vehicles", "warehouse demand"],
        "rules": {"all": ["gig worker law"], "India": ["National Logistics Policy", "motor vehicle aggregator guidelines"]}},
    "aviation_defence": {
        "label": "Aviation, space & defence", "raw": r"aviat|aerospace|airline|aircraft|defen[cs]e|arms|space|military|satellite|weapon|drone|shipbuild|firearm|airport",
        "search": ["airlines", "aerospace and defence companies", "space startups"],
        "pain": ["flight cancellation refund", "flight delays", "lost baggage"],
        "market": ["air travel demand", "defence orders", "aircraft deliveries", "space startup funding"],
        "rules": {"all": ["aviation safety rules"], "India": ["DGCA rules", "defence procurement policy"], "US": ["FAA rule"]}},
    "automotive": {
        "label": "Cars & mobility", "raw": r"automo|automobile|motor|vehicle|car dealer|tire|tyre|bicycle|scooter|electric car|auto part",
        "search": ["electric vehicles", "car makers", "two wheeler market"],
        "pain": ["electric vehicle charging problems", "car service complaints", "vehicle delivery delay"],
        "market": ["electric vehicle sales", "battery prices", "car sales data", "charging network expansion"],
        "rules": {"all": ["vehicle emission rules", "EV subsidy"], "India": ["PM E-DRIVE scheme", "vehicle safety rules India"], "EU": ["EU car CO2 rules"]}},
    "energy": {
        "label": "Energy & utilities", "raw": r"energy|oil|gas|petrol|electric(al)? (util|power)|electricity|solar|wind power|nuclear|coal|utilit|renewable|water supply|power generation|waste|recycl|environment",
        "search": ["renewable energy companies", "power utilities", "solar energy"],
        "pain": ["high electricity bills", "power cuts complaints", "solar installation problems"],
        "market": ["oil prices", "solar power capacity", "electricity demand", "battery storage projects"],
        "rules": {"all": ["renewable energy policy", "carbon tax"], "India": ["electricity rules India", "PM Surya Ghar scheme"]}},
    "telecom": {
        "label": "Telecom", "raw": r"telecom|wireless|broadband|mobile (phone|network|tele)|internet service|cable tele|fib(er|re)|voip",
        "search": ["telecom operators", "broadband providers", "5G networks"],
        "pain": ["slow internet complaints", "mobile network problems", "recharge plan price increase"],
        "market": ["mobile tariff increase", "5G rollout", "broadband subscribers", "satellite internet"],
        "rules": {"all": ["telecom regulation", "spectrum auction"], "India": ["TRAI recommendations"], "US": ["FCC rule"]}},
    "media_entertainment": {
        "label": "Media & entertainment", "raw": r"media|entertain|film|music|tele(vision|vis)|broadcast|publish|newspaper|magazine|radio|animation|record label|book|comic|news|theat|streaming|mass media|motion picture|journal",
        "search": ["streaming platforms", "media companies", "film and music industry"],
        "pain": ["streaming subscription price increase", "too many streaming subscriptions", "ads on streaming platforms"],
        "market": ["streaming subscribers", "advertising revenue media", "box office", "AI in media production"],
        "rules": {"all": ["copyright AI training"], "India": ["Broadcasting Services Bill"]}},
    "games_toys": {
        "label": "Games, toys & sports", "raw": r"video gam|interactive entert|game|toy|esport|gambl|casino|betting|lotter|sport|fitness|gym|recreation",
        "search": ["gaming companies", "mobile games", "sports business"],
        "pain": ["game bugs and server problems", "in app purchase complaints", "gym membership cancellation"],
        "market": ["mobile gaming revenue", "game studio layoffs", "esports growth", "fitness market"],
        "rules": {"all": ["online gambling regulation"], "India": ["online gaming law India"]}},
    "marketing_ads": {
        "label": "Marketing & advertising", "raw": r"advertis|marketing|public relation|market research|branding|promotion|design agency",
        "search": ["advertising agencies", "digital marketing", "marketing technology"],
        "pain": ["ads not bringing customers", "rising cost of online ads", "measuring marketing results"],
        "market": ["advertising spending", "AI in marketing", "influencer marketing", "third party cookies"],
        "rules": {"all": ["advertising standards ruling", "online privacy law"], "India": ["ASCI guidelines"]}},
    "property_construction": {
        "label": "Property & construction", "raw": r"real estate|property|construct|architect|engineering|building|infrastruct|homebuild|cement|cowork|interior|civil",
        "search": ["real estate companies", "construction companies", "housing market"],
        "pain": ["home delivery delay by builder", "high rent", "property fraud"],
        "market": ["housing sales", "home loan rates", "office space demand", "construction costs"],
        "rules": {"all": ["housing policy"], "India": ["RERA order"], "UK": ["planning reform"]}},
    "industrial": {
        "label": "Manufacturing & machinery", "raw": r"manufactur|machin|industrial|tool|equipment|robot|automation|steel|metal|packag|conglomerate|heavy|paper|printing|plastic|glass|engine|instrument",
        "search": ["manufacturing companies", "industrial automation", "machinery makers"],
        "pain": ["spare parts delay", "machine downtime", "rising raw material costs"],
        "market": ["manufacturing PMI", "steel prices", "factory automation", "supply chain disruption"],
        "rules": {"all": ["import tariffs"], "India": ["PLI scheme", "quality control orders BIS"]}},
    "chemicals_mining": {
        "label": "Chemicals & mining", "raw": r"chemic|mining|mineral|gold|fertili[sz]|paint|coating|diamond|material",
        "search": ["chemical companies", "mining companies"],
        "pain": ["fertiliser shortage", "chemical supply delays"],
        "market": ["commodity prices", "specialty chemicals demand", "critical minerals supply"],
        "rules": {"all": ["mining regulation", "chemical safety rules"], "India": ["mineral block auction"]}},
    "fashion_beauty": {
        "label": "Fashion & beauty", "raw": r"fashion|cloth|apparel|textile|cosmetic|beauty|jewel|footwear|shoe|luxury|watch|perfume|personal care|eyewear|sportswear|lingerie",
        "search": ["fashion brands", "beauty brands", "D2C beauty"],
        "pain": ["clothes size and return problems", "skin care side effects", "poor quality clothes online"],
        "market": ["fashion demand", "beauty brand funding", "luxury spending", "resale fashion"],
        "rules": {"all": ["cosmetics regulation", "textile tariffs"], "India": ["textile policy India"]}},
    "electronics": {
        "label": "Electronics & hardware", "raw": r"electron|semiconduct|computer hardware|computer|chip|consumer elec|hardware|photograph|camera|optic|audio|home appliance|smartphone|lighting|battery|storage",
        "search": ["consumer electronics companies", "semiconductor companies", "gadget makers"],
        "pain": ["product repair and warranty problems", "battery life complaints", "gadget overheating"],
        "market": ["semiconductor supply", "smartphone shipments", "memory chip prices", "AI hardware"],
        "rules": {"all": ["chip export controls", "right to repair"], "India": ["electronics PLI scheme", "BIS certification electronics"]}},
    "agriculture": {
        "label": "Agriculture", "raw": r"agricult|agri|farm|seed|crop|forest|fish|aquacult|livestock|horticult|plantation|palm oil|sugar",
        "search": ["agritech companies", "agriculture business"],
        "pain": ["low crop prices for farmers", "farm input costs", "crop damage"],
        "market": ["crop prices", "agritech funding", "monsoon forecast", "food export demand"],
        "rules": {"all": ["agricultural export policy"], "India": ["MSP announcement", "PM-KISAN"]}},
    "professional": {
        "label": "Professional services", "raw": r"consult|professional serv|legal|law|account|audit|human resource|recruit|staffing|employment|management|security serv|facility|event|nonprofit|non-profit|charity|government",
        "search": ["consulting firms", "recruitment companies", "professional services"],
        "pain": ["consulting fees too high", "hard to hire skilled people", "slow recruitment process"],
        "market": ["hiring trends", "consulting demand", "AI in professional services", "job market data"],
        "rules": {"all": ["labour law changes"], "India": ["new labour codes"]}},
}
# What people type into an app store to find companies of this kind (only used when the company has an app itself).
APP_SEARCH = {"investing": ["stock trading"], "payments_banking": ["payments app", "digital bank"], "insurance": ["insurance app"],
              "education": ["learning app"], "healthcare": ["doctor appointment"], "restaurants": ["food delivery"], "food_drink": ["food delivery"],
              "ecommerce": ["online shopping", "grocery delivery"], "retail": ["grocery shopping"], "travel_hotels": ["hotel booking", "flight booking"],
              "transport_logistics": ["cab booking", "courier"], "telecom": ["mobile recharge"], "media_entertainment": ["streaming"],
              "fashion_beauty": ["fashion shopping", "beauty shopping"], "property_construction": ["property search"],
              "marketing_ads": ["email marketing"], "automotive": ["used cars"], "aviation_defence": ["flight booking"], "internet": ["social app"]}
LABEL = {k: v["label"] for k, v in INDUSTRIES.items()}

_REGION = {"India": "India", "UK": "UK", "United Kingdom": "UK", "England": "UK", "USA": "US", "US": "US", "United States": "US", "Germany": "EU", "France": "EU",
           "Netherlands": "EU", "Ireland": "EU", "Italy": "EU", "Spain": "EU", "Sweden": "EU", "Denmark": "EU", "Finland": "EU",
           "Poland": "EU", "Europe": "EU"}


def watch_list(industry: str, countries: list[str]) -> dict[str, list[str]]:
    """News topics for a company of this industry in these countries (home country first)."""
    d = INDUSTRIES[industry]
    home = countries[0] if countries else ""
    regions = list(dict.fromkeys(_REGION[c] for c in countries[:3] if c in _REGION))
    rules = [r for g in regions for r in d["rules"].get(g, [])] + d["rules"]["all"]

    def local(topic: str) -> str:
        return f"{topic} {home}" if home and home.lower() not in topic.lower() else topic
    return {"search": list(d["search"]), "pain": list(d["pain"]), "market": [local(m) for m in d["market"]],
            "rules": [r if r in sum((d["rules"].get(g, []) for g in regions), []) else local(r) for r in rules][:4]}
