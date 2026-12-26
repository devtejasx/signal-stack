"""What exactly does a company do? 186 niches below the 30 industries, each with the words people use for it.

An industry is too broad to search news with: Strava is "Games, toys & sports", and then the app reads about mobile games. A niche is chosen by
comparing the company's own words with the description of each niche (sentence vectors, nothing to train). When no niche fits well enough,
the industry guide is used as before.

Each line: industry | name | what such a company says about itself | search words for news (the first is the most typical)
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .embed import embed

_LIST = """
software | CRM and sales software | customer relationship management CRM platform for sales teams, pipeline, leads, contacts, deals | CRM software; sales software; customer relationship management
software | Customer support software | help desk software, tickets, live chat, customer service agents, contact centre platform | customer service software; help desk software; AI customer support
software | Accounting and invoicing software | accounting software, invoices, GST, bookkeeping, expenses, billing for small businesses | accounting software; invoicing software; GST software
software | HR and payroll software | HR software, payroll, attendance, employee records, recruiting, performance reviews | HR software; payroll software; HR tech
software | Project and teamwork software | project management, tasks, boards, team collaboration, workflows, work management | project management software; collaboration tools; work management software
software | Notes and knowledge apps | notes app, documents, wiki, knowledge base, connected workspace, to-do lists | note taking app; productivity apps; AI workspace
software | Design tools | graphic design, templates, photo editor, logos, presentations, UI design, creative software | design software; graphic design tools; AI design tools
software | Website builders and hosting | website builder, web hosting, domains, WordPress, create a website | website builder; web hosting; domain names
software | Online store software | ecommerce platform to build an online store, checkout, storefront, sell online for merchants | ecommerce platform; online store builder; D2C software
software | Developer tools | developers, APIs, code, deploy, testing, git, software engineering, SDK | developer tools; API platform; AI coding tools
software | Data and analytics software | data warehouse, analytics, business intelligence, dashboards, data pipelines, database | data analytics software; business intelligence; data platform
software | AI assistants and models | AI assistant, chatbot, large language model, generative AI, AI agents, AI research | AI assistant; generative AI; AI models
software | Marketing automation software | email marketing, campaigns, marketing automation, newsletters, customer engagement, push notifications | marketing automation; email marketing software; customer engagement platform
software | Video meetings and business chat | video conferencing, meetings, team chat, webinars, calls | video conferencing; business messaging; online meetings
software | E-signature and document software | electronic signature, contracts, PDF, document management, forms | e-signature; contract management software; document software
software | ERP and inventory software | ERP, inventory management, manufacturing software, procurement, order management | ERP software; inventory software; supply chain software
software | Cloud infrastructure | cloud computing, servers, storage, GPU, data centre, infrastructure for applications | cloud computing; cloud infrastructure; data centres
software | Restaurant and shop billing software | point of sale, POS, billing for restaurants and shops, orders, kitchen display | restaurant software; POS system; billing software
software | Health software | software for clinics and hospitals, electronic health records, practice management | health tech software; electronic health records; hospital software
software | Legal and compliance software | legal software, compliance automation, audit, risk management, law firms | legal tech; compliance software; regtech
software | Automation and no-code tools | no-code, low-code, automate workflows, integrations, robotic process automation | no-code tools; workflow automation; RPA software
software | Travel and expense software | corporate travel, expense reports, business trips, spend management, corporate cards | expense management software; corporate travel; spend management
it_services | IT consulting and outsourcing | IT services, consulting, digital transformation, outsourcing, systems integration, global delivery | IT services; IT outsourcing; digital transformation
it_services | Software development agencies | custom software development, mobile app development, web development agency, hire developers | software development company; app development; IT staffing
it_services | Call centres and business process services | BPO, call centre, customer experience outsourcing, back office | BPO industry; call centre outsourcing; customer experience outsourcing
cybersecurity | Security software for companies | endpoint security, threat detection, cloud security, firewall, SOC, zero trust | cybersecurity companies; cloud security; ransomware
cybersecurity | Passwords, identity and privacy apps | password manager, identity verification, VPN, two-factor login, privacy protection | password manager; identity security; VPN app
internet | Social networks | social network, share photos and videos, followers, communities, short videos | social media platforms; short video apps; online communities
internet | Dating and matrimony | dating app, matches, relationships, matrimony, marriage profiles | dating apps; matrimony sites; online dating
internet | Messaging apps | messaging app, chat with friends, voice calls, encrypted messages | messaging apps; encrypted messaging; chat app
internet | Search and browsers | search engine, web browser, private browsing, answers | search engines; web browser; AI search
internet | Jobs and hiring sites | job search, hiring, recruiters, vacancies, resumes, careers, gig work | job portals; online recruitment; hiring trends
internet | Creator platforms | creators, subscriptions from fans, newsletters, membership, monetise content | creator economy; creator platform; newsletters
internet | Classifieds | classified ads, buy and sell locally, second-hand listings, local services listings | online classifieds; local listings; second hand marketplace
internet | Maps and local reviews | reviews of local businesses, maps, directions, places nearby | local reviews; maps app; local search
internet | Family, parenting and kids apps | parents, pregnancy, baby tracking, kids app, family organiser | parenting app; kids apps; family tech
internet | Personal safety and caller apps | caller ID, spam blocking, location sharing, safety app | spam calls; caller ID app; personal safety app
ecommerce | Online marketplaces | online shopping marketplace, sellers, electronics, fashion, home, deals, delivery | ecommerce marketplace; online shopping; festive season sales
ecommerce | Quick grocery delivery | groceries delivered in minutes, quick commerce, fruits, vegetables, daily essentials | quick commerce; online grocery; grocery delivery
ecommerce | Refurbished and second-hand goods | sell your old phone, refurbished phones, used electronics, pre-owned, resale | refurbished phones; resale market; second hand electronics
ecommerce | Gifts and flowers | gifts, flowers, cakes, personalised gifts, same-day delivery | online gifting; flower delivery; gifting market
ecommerce | Business-to-business marketplaces | wholesale marketplace, suppliers, bulk orders, B2B trade, retailers order stock | B2B ecommerce; wholesale marketplace; B2B marketplace
ecommerce | Handmade and unique goods | handmade, artisans, crafts, vintage, unique products from small sellers | handmade marketplace; artisans online; craft sellers
retail | Supermarkets and grocery stores | supermarket, groceries, stores, fresh food, weekly offers | supermarkets; grocery prices; grocery retail
retail | Furniture and home goods | furniture, mattress, sofa, home decor, beds, bedding, kitchenware | furniture market; home decor brands; mattress brands
retail | Furniture and appliance rental | furniture on rent, rent appliances, monthly rental plans, sofa, bed, fridge, washing machine on rent | furniture rental; appliance rental; rental economy
retail | Home improvement and tools | DIY, tools, paint, hardware store, home improvement, garden | home improvement retail; paint companies; DIY stores
retail | Department and discount stores | department store, discount stores, clothing and household goods, shopping centres | retail chains; department stores; discount retail
retail | Pet supplies | pet food, dogs, cats, pet care products, pet parents | pet care market; pet food; pet supplies
retail | Baby and kids products | baby products, diapers, toys, kids clothing, mothers, newborn | baby products; kids products brands; diapers
retail | Books and stationery | books, bookstore, stationery, notebooks, pens | bookstores; stationery brands; book sales
retail | Kitchen and household products | cookware, bottles, kitchen appliances, cleaning products, home essentials | cookware brands; household products; kitchen appliances
payments_banking | Payment apps and wallets | UPI payments, mobile recharge, pay bills, wallet, send money to friends, scan and pay | UPI payments; payments app; digital wallet
payments_banking | Payment gateways for businesses | accept payments online, payment gateway, merchants, payouts, checkout, payment infrastructure | payment gateway; payment aggregator; merchant payments
payments_banking | App-only banks | online bank, open a free account, current account, salary, money pots, spending, debit card, banking app | digital bank; neobank; challenger bank
payments_banking | Banks | bank, savings account, loans, deposits, branches, net banking | banks; bank deposits; bank lending
payments_banking | Credit cards and rewards | credit card, credit card bill payment, rewards, credit score, creditworthy members | credit cards; credit card rewards; credit score
payments_banking | Personal loans and pay later | personal loan, instant loan, pay later, EMI, borrow money | digital lending; personal loans; buy now pay later
payments_banking | International money transfer | send money abroad, overseas transfer, exchange rate, multi-currency account, remittance | international money transfer; remittances; cross-border payments
payments_banking | Loans for small businesses | business loans, working capital, invoice financing, MSME credit | MSME lending; business loans; invoice financing
payments_banking | Crypto exchanges | buy bitcoin, crypto exchange, trade crypto, wallet, blockchain | crypto exchange; bitcoin; crypto regulation
investing | Stock brokers and trading apps | demat account, trading platform, stocks, mutual funds, options, brokerage, invest in shares | stock brokers; online trading; retail investors
investing | Mutual funds and robo-advisers | mutual funds, SIP, automated investing, portfolio, financial goals, ETFs | mutual funds; robo advisor; SIP inflows
investing | Asset and wealth managers | asset management, wealth management, funds, private clients, institutional investors | wealth management; asset management; investment funds
investing | Venture capital and private equity | venture capital, private equity, portfolio companies, startup investors | venture capital; private equity; startup funding
investing | Money and budgeting apps | budgeting, track spending, savings goals, personal finance, net worth | personal finance app; budgeting app; household savings
investing | Gold and precious metals | digital gold, gold loan, gold coins, silver, bullion | gold prices; digital gold; gold loan
insurance | Insurance comparison sites | compare insurance, policies from many insurers, buy insurance online, term plans | online insurance; insurance comparison; insurtech
insurance | Health insurance | health insurance, cashless hospitals, family cover, medical claims | health insurance; medical insurance; insurance claims
insurance | Car and general insurance | car insurance, bike insurance, travel insurance, claims, general insurer | motor insurance; car insurance; general insurance
insurance | Life insurance and pensions | life insurance, pension, retirement, annuity, term insurance | life insurance; pension; retirement savings
education | Language learning | learn a language, lessons, vocabulary, speaking practice, bite-sized lessons | language learning; language learning app; English learning
education | Online courses and certificates | online courses, certificates, degrees, professional skills, instructors | online courses; upskilling; edtech
education | School tutoring and test preparation | tutoring, exam preparation, NEET, JEE, live classes, school students, homework | test prep; online tutoring; coaching centres
education | Study abroad services | study abroad, university applications, student visa, admissions counselling, IELTS | study abroad; student visa; international students
education | Coding and tech bootcamps | learn to code, bootcamp, data science course, placement, tech careers | coding bootcamp; tech upskilling; data science courses
education | Schools and universities | university, school, campus, students, faculty, admissions, degree programmes | universities; higher education; private schools
education | Software for schools | school management software, teachers, classroom, learning management system | school software; learning management system; classroom technology
healthcare | Doctor booking and online consultation | book doctor appointments, online consultation, find doctors, telemedicine, clinics | online doctor consultation; telemedicine; digital health
healthcare | Hospitals and clinics | hospital, multi-speciality, surgery, beds, patients, treatment, clinic chain | hospital chains; private hospitals; clinics
healthcare | Online pharmacies | order medicines online, pharmacy, prescriptions, health products delivered | online pharmacy; e-pharmacy; medicine delivery
healthcare | Lab tests and diagnostics | blood test, lab tests at home, diagnostics, health check-up, radiology | diagnostic labs; health check-ups; blood tests at home
healthcare | Eyewear and eye care | eyeglasses, sunglasses, contact lenses, frames, spectacles, eye test, optical stores | eyewear; eyeglasses; optical retail
healthcare | Mental health and meditation | therapy, meditation, sleep, stress, mindfulness, counselling | mental health app; meditation app; online therapy
healthcare | Women's health | period tracker, fertility, pregnancy care, menopause, women's health | women's health; femtech; fertility clinics
healthcare | Dental care | dentist, aligners, teeth, braces, dental clinics, toothbrush | dental clinics; clear aligners; oral care
healthcare | Medical devices | medical devices, glucose monitor, diagnostics equipment, surgical instruments | medical devices; health monitoring devices; medtech
healthcare | Elder and home care | home nursing, elder care, physiotherapy at home, caregivers | elder care; home healthcare; senior living
healthcare | Animal health | veterinary clinic, vets, animal health, pet insurance | veterinary care; animal health; pet health
pharma_biotech | Medicine makers | pharmaceutical company, generic medicines, tablets, manufacturing, clinical research | pharmaceutical companies; generic drugs; drug approvals
pharma_biotech | Biotech | biotechnology, gene therapy, drug discovery, clinical trials, vaccines | biotech; drug discovery; clinical trials
pharma_biotech | Vitamins and supplements | vitamins, protein powder, supplements, nutrition, wellness products, gummies | nutrition supplements; protein powder; wellness brands
food_drink | Snacks and packaged food | snacks, packaged food, chips, biscuits, noodles, ready to eat, healthy snacks | packaged food; snack brands; healthy snacks
food_drink | Tea and coffee brands | tea, coffee beans, roasted, brew, tea gifts, cold brew, estates | coffee brands; tea brands; coffee prices
food_drink | Plant-based and dairy-free food | oat drink, plant-based milk, vegan, dairy-free, meat alternatives | plant-based milk; plant-based food; vegan products
food_drink | Dairy | milk, cheese, butter, yoghurt, dairy farmers, ghee | dairy companies; milk prices; dairy products
food_drink | Meat and seafood | fresh meat, chicken, fish, seafood, mutton, cuts delivered | meat delivery; seafood; poultry prices
food_drink | Beer, wine and spirits | beer, brewery, wine, whisky, spirits, distillery, craft beer | beer market; liquor companies; alcohol tax
food_drink | Soft and energy drinks | soft drinks, energy drink, juice, sparkling water, bottled water, hydration | soft drinks; energy drinks; bottled water
food_drink | Chocolate, sweets and bakery | chocolate, sweets, cakes, bakery, biscuits, ice cream, desserts | chocolate makers; bakery chains; ice cream brands
food_drink | Spices, oils and staples | spices, cooking oil, rice, flour, pulses, masala, organic staples | edible oil prices; spices brands; organic food
food_drink | Meal kits and diet food | meal kit, recipes, healthy meals delivered, diet plans, calories | meal kits; healthy meals delivery; diet food
restaurants | Food delivery apps | order food online, restaurants near you, delivery partners, food delivery | food delivery apps; food delivery; restaurant delivery
restaurants | Surplus food and food waste | food waste, surplus food, unsold food from shops, save food, rescue food | food waste; surplus food; food waste app
restaurants | Fast food and restaurant chains | burgers, pizza, menu, outlets, dine-in, restaurant chain, franchise | restaurant chains; quick service restaurants; fast food
restaurants | Cafe chains | cafe, coffee shop, outlets, barista, drinks and snacks | cafe chains; coffee shops; coffee chain expansion
restaurants | Table booking and dining out | book a table, restaurants, dining offers, reservations, reviews | restaurant reservations; dining out; dining offers
travel_hotels | Holiday homes and short stays | holiday rentals, vacation homes, hosts, unique stays, apartments for guests | short-term rentals; holiday rentals; vacation rental rules
travel_hotels | Hotel and flight booking sites | book hotels and flights, compare prices, travel deals, holiday packages | online travel booking; travel booking sites; travel demand
travel_hotels | Hotels and resorts | hotels, resorts, rooms, luxury stay, spa, hospitality group | hotel chains; hotel occupancy; hotel openings
travel_hotels | Train and bus tickets | book train tickets, bus booking, seat, PNR status, routes | train ticket booking; bus booking; rail travel
travel_hotels | Tours and activities | tours, activities, sightseeing, guided trips, adventure travel, experiences | tours and activities; adventure travel; tourism
travel_hotels | Luggage and travel gear | luggage, suitcase, backpacks, travel bags, trolley | luggage brands; travel bags; backpacks
transport_logistics | Parcel and last-mile delivery | parcel delivery, courier, shipping for ecommerce, last-mile, tracking, pin codes | parcel delivery; courier companies; last mile delivery
transport_logistics | Freight and trucking | freight, trucks, full truck load, transporters, cargo, supply chain | freight rates; trucking; freight forwarding
transport_logistics | Ride-hailing and taxis | book a ride, taxi, cab, drivers, bike taxi, auto rickshaw | ride hailing; taxi apps; bike taxi
transport_logistics | Car rental and car sharing | rent a car, self-drive cars, car sharing, subscription cars | car rental; car sharing; self-drive cars
transport_logistics | Shared scooters and bikes | shared scooters, e-bikes, rent by the minute, micromobility, unlock | electric scooter sharing; micromobility; bike sharing
transport_logistics | Warehousing and fulfilment | warehouse, fulfilment centres, storage, pick and pack, 3PL | warehousing; fulfilment centres; third-party logistics
transport_logistics | Shipping lines and ports | container shipping, port, vessels, maritime, terminal | container shipping; ports; shipping rates
transport_logistics | Moving and storage | packers and movers, relocation, self storage, house shifting | packers and movers; self storage; relocation services
aviation_defence | Airlines | airline, flights, fly, destinations, cabin, check-in | airlines; airfares; air travel demand
aviation_defence | Space and satellites | satellite, rocket, launch vehicle, space, orbit, earth observation | space startups; satellite launch; private space companies
aviation_defence | Defence and drones | defence, military, drones, missiles, surveillance, armed forces | defence companies; drones; defence orders
automotive | Electric scooters and motorcycles | electric scooter, e-scooter, two-wheeler, charge your scooter, charging grid, range, service request, ride modes | electric scooters; electric two-wheelers; EV sales
automotive | Electric cars and charging | electric car, EV, charging stations, battery range, autopilot | electric cars; EV charging; electric vehicle sales
automotive | Car and motorcycle makers | cars, SUVs, motorcycles, dealers, test drive, vehicles | car makers; car sales; two-wheeler sales
automotive | Used cars | buy used cars, sell your car, certified pre-owned, inspection | used cars; used car market; pre-owned cars
automotive | Car parts, tyres and service | tyres, spare parts, car service, garage, batteries, accessories | auto parts; tyre companies; car service
automotive | Bicycles and e-bikes | bicycle, e-bike, cycling, bikes, helmets | bicycle makers; e-bikes; cycling market
energy | Solar and renewable energy | solar panels, rooftop solar, wind, renewable energy, clean power | rooftop solar; renewable energy; solar companies
energy | Oil and gas | oil, gas, fuel stations, refinery, petrol, exploration | oil prices; fuel prices; refineries
energy | Electricity and utilities | electricity, power supply, energy tariff, smart meter, utility | electricity prices; power companies; smart meters
energy | Batteries and storage | battery, energy storage, lithium cells, battery recycling | battery makers; energy storage; lithium batteries
energy | Recycling and waste | recycling, waste collection, scrap, circular economy, plastic waste | recycling; waste management; plastic waste rules
telecom | Mobile and broadband operators | mobile plans, prepaid, 5G, broadband, SIM, data, fibre | telecom operators; mobile tariffs; broadband
telecom | Phone systems and messaging for companies | cloud telephony, SMS API, WhatsApp business API, business phone | cloud telephony; WhatsApp Business API; CPaaS
telecom | Satellite internet and telecom equipment | satellite internet, antennas, telecom equipment, network gear | satellite internet; telecom equipment; 5G equipment
media_entertainment | Video streaming | watch movies and shows, streaming, originals, series, live sports | video streaming; streaming platforms; OTT platforms
media_entertainment | Music and podcasts | listen to music, podcasts, playlists, artists, audio, songs | music streaming; podcasts; audio streaming
media_entertainment | News publishers | news, journalism, newspaper, breaking news, reporters, subscribers | news publishers; digital news; newspaper industry
media_entertainment | Film, TV and events | film studio, cinema, television, movie tickets, concerts, live events | cinema chains; film industry; live events
media_entertainment | Books, comics and stories | ebooks, audiobooks, comics, stories, authors, publishing | ebooks; audiobooks; publishing industry
games_toys | Mobile and computer games | game, players, play, levels, multiplayer, console, game studio | mobile games; gaming companies; game studios
games_toys | Fitness and running apps | track your runs and rides, running, cycling, workouts, activity tracker, athletes, steps | fitness apps; running; fitness tracker
games_toys | Gyms and fitness studios | gym, membership, yoga, group classes, trainers, fitness centre, workout classes | gym chains; fitness studios; fitness industry
games_toys | Fantasy sports and betting | fantasy cricket, betting, odds, rummy, poker, online gaming for money | fantasy sports; online betting; real money gaming
games_toys | Toys | toys, dolls, building blocks, kids play, board games | toy makers; toy sales; board games
games_toys | Sports and outdoor gear | sports equipment, outdoor gear, hiking, camping, cricket bats, action camera | sporting goods; outdoor gear; sports equipment
games_toys | Sports leagues and scores | live scores, league, teams, matches, sports fans | sports leagues; live sports apps; sports rights
marketing_ads | Advertising agencies | advertising agency, creative campaigns, brand strategy, media buying | advertising agencies; ad spending; brand campaigns
marketing_ads | Advertising technology | ad network, programmatic advertising, ad exchange, targeting, publishers and advertisers | adtech; programmatic advertising; digital ad spending
marketing_ads | Influencer and social media marketing | influencer marketing, creators for brands, social media management | influencer marketing; social media marketing; creator campaigns
marketing_ads | Market research and surveys | surveys, consumer insights, market research, polls, panels | market research; consumer survey; survey tools
property_construction | Property search sites | homes for sale, flats for rent, property listings, brokers, buy a house | property portals; housing sales; rents
property_construction | Home builders and developers | residential projects, apartments, real estate developer, townships | real estate developers; housing launches; home prices
property_construction | Offices and coworking | coworking, office space, flexible workspace, desks, meeting rooms | coworking; office space demand; flexible offices
property_construction | Interior design and renovation | interior design, modular kitchen, home renovation, home interiors | home interiors; home renovation; modular kitchens
property_construction | Construction and engineering companies | construction, infrastructure projects, contractors, civil engineering, bridges, roads | construction companies; infrastructure projects; engineering contracts
property_construction | Building materials | cement, tiles, steel for buildings, pipes, glass, bricks | cement prices; building materials; tiles
property_construction | Student housing and co-living | co-living, hostels, student accommodation, PG, shared flats | co-living; student housing; rental housing
professional | Home services | home cleaning, plumbers, electricians, beauty services at home, appliance repair, professionals at your doorstep | home services; home cleaning; on-demand home services
professional | Law and accounting firms | law firm, lawyers, audit, tax advisory, accountants | law firms; accounting firms; tax advisory
professional | Management consulting | strategy consulting, advisory, management consultants, business transformation | consulting firms; management consulting; advisory services
professional | Staffing and payroll services | staffing, temporary workers, contract employees, recruitment agency | staffing companies; temporary staffing; hiring
professional | Business registration and filing help | company registration, trademark, GST filing, legal documents online | company registration; tax filing; trademark filing
professional | Weddings and event services | wedding planning, venues, photographers, event management | wedding industry; event management; wedding planning
industrial | Industrial machines and automation | machines, industrial automation, robotics, factory equipment, sensors | industrial automation; machine makers; factory robots
industrial | Metals, packaging and materials | steel, aluminium, packaging, plastics, films, industrial materials | steel prices; packaging industry; aluminium
industrial | Electrical equipment | switchgear, transformers, cables, motors, electrical equipment | electrical equipment; cables and wires; transformers
industrial | Home appliances | washing machine, refrigerator, air conditioner, fans, vacuum cleaner, appliances | home appliances; air conditioners; appliance makers
chemicals_mining | Chemicals and paints | chemicals, speciality chemicals, coatings, adhesives, paints | chemical companies; speciality chemicals; paints
chemicals_mining | Mining and minerals | mining, coal, iron ore, copper, minerals, rare earths | mining companies; iron ore; rare earths
fashion_beauty | Skincare and cosmetics brands | skincare, face wash, serum, shampoo, natural ingredients, makeup, sunscreen | skincare brands; beauty brands; cosmetics
fashion_beauty | Beauty shops | beauty products online, makeup brands, cosmetics store, fragrances | beauty retail; online beauty; cosmetics retail
fashion_beauty | Clothing brands | clothing, fashion, dresses, jeans, t-shirts, collection, menswear, womenswear | fashion brands; apparel sales; clothing retailers
fashion_beauty | Shoes and sportswear | shoes, sneakers, running shoes, sportswear, activewear | sneakers; sportswear brands; footwear
fashion_beauty | Jewellery and watches | jewellery, diamonds, gold rings, watches, necklaces | jewellery brands; lab-grown diamonds; watch makers
fashion_beauty | Shaving and men's grooming | razors, beard, men's grooming, shaving, trimmer | men's grooming; razor brands; personal care
electronics | Headphones, speakers and wearables | earbuds, headphones, wireless speakers, smartwatch, neckband, sound | earbuds; smartwatches; audio brands
electronics | Smartphones and computers | smartphone, laptop, tablet, camera, display, processor | smartphone sales; laptop market; phone makers
electronics | Smart home and cameras | smart home, security camera, smart lock, doorbell, lights | smart home devices; home security cameras; smart locks
electronics | Chips and components | semiconductor, chips, wafers, electronic components, sensors | semiconductor companies; chip makers; memory chips
electronics | TVs and home entertainment | television, smart TV, projector, soundbar | TV makers; smart TV; home entertainment
agriculture | Farming inputs and equipment | seeds, fertiliser, crop protection, tractors, farmers | fertiliser; tractors; seed companies
agriculture | Farm technology and markets | farmers sell produce, agritech, crop advice, farm to business supply | agritech; farm produce prices; farmers market platform
"""


@lru_cache(maxsize=1)
def table() -> list[dict]:
    out = []
    for line in _LIST.strip().splitlines():
        industry, label, about, search = (x.strip() for x in line.split("|"))
        out.append({"industry": industry, "label": label, "about": about, "search": [x.strip() for x in search.split(";")]})
    return out


@lru_cache(maxsize=1)
def _vectors() -> np.ndarray:
    return embed([f"{n['label']}. {n['about']}. {', '.join(n['search'])}" for n in table()])


def similarities(texts: list[tuple[str, float]]) -> np.ndarray:
    """How close is each niche to what the company says? Several short texts count better than one long one, whose meaning blurs."""
    texts = [(t, w) for t, w in texts if t and t.strip()]
    if not texts:
        return np.zeros(len(table()), np.float32)
    s = embed([t for t, _ in texts]) @ _vectors().T
    w = np.array([w for _, w in texts], np.float32)
    return (s * w[:, None]).sum(0) / w.sum()


# How much each source says about what a company does. Tuned on 50 well-known companies; many other values give the same result.
WEIGHTS = {"head": 2, "app": 2, "about": 1, "known": 1, "headings": 0.5, "body": 1, "news": 0.5}
CLASSIFIER = 0.3  # The industry model has a say. With 0.1 well-known brands come out as well, but on 317 websites of all kinds it is worse (54 % instead of 58 %).
UNSURE = 0.3      # below this we know too little, and the general guide of the industry is used


def choose(evidence: dict[str, str], industry_p: dict[str, float]) -> dict | None:
    """-> {"label", "industry", "score", "options": [(industry, share)]} or None when there is nothing to go by."""
    texts = [(evidence.get(k, ""), w) for k, w in WEIGHTS.items() if (evidence.get(k) or "").strip(" .")]
    if not texts:
        return None
    s = similarities(texts) + CLASSIFIER * np.array([industry_p.get(n["industry"], 0) for n in table()])
    if len(texts) == 1 and (evidence.get("known") or "").strip(" ."):  # one line from the built-in list is all we have: stay in the industry it names
        s = s - np.array([n["industry"] != max(industry_p, key=industry_p.get) for n in table()])
    best: dict[str, float] = {}
    for n, x in zip(table(), s):
        best[n["industry"]] = max(best.get(n["industry"], -1), float(x))
    keys = sorted(best, key=best.get, reverse=True)
    share = np.exp((np.array([best[k] for k in keys]) - best[keys[0]]) / 0.05)
    share /= share.sum()
    top = table()[int(s.argmax())]
    return {**top, "score": round(float(s.max()), 3), "options": [(k, round(float(x), 3)) for k, x in zip(keys, share)]}


def find(label: str) -> dict | None:
    return next((n for n in table() if n["label"] == label), None)


def nearest(text: str, n: int = 3) -> list[str]:
    s = similarities([(text, 1)])
    return [table()[i]["label"] for i in np.argsort(-s)[:n]]


def alike(a: str, b: str) -> float:
    """How close are two niches? Electric scooters and electric cars are close, electric scooters and taxis are not."""
    names = [n["label"] for n in table()]
    if a not in names or b not in names:
        return 0.0
    return float(_vectors()[names.index(a)] @ _vectors()[names.index(b)])


def watch_list(niche: dict, general: dict[str, list[str]], home: str) -> dict[str, list[str]]:
    """News topics for this niche. From the guide of the whole industry only the topics that fit are kept."""
    def local(t: str) -> str:
        return f"{t} {home}" if home and home.lower() not in t.lower() else t
    one, two, three = (niche["search"] * 3)[:3]
    own = embed([f"{niche['label']}. {niche['about']}"])[0]

    def fitting(topics: list[str], least: float, n: int) -> list[str]:
        if not topics:
            return []
        s = embed(topics) @ own
        return [topics[i] for i in np.argsort(-s)[:n] if s[i] >= least]
    return {"search": niche["search"], "pain": [f"{one} complaints", f"{two} problems", *fitting(general["pain"], 0.35, 1)],
            "market": [local(f"{one} market"), local(two), local(three), *fitting(general["market"], 0.3, 2)],
            "rules": [local(f"{one} regulation"), *fitting(general["rules"], 0.25, 2)]}
