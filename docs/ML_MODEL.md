# The built-in machine-learning models

Signal Stack works without any AI service. These models ship with the project (about 15 MB) and run on numpy and scikit-learn.

| Model | Job | How it was made |
|---|---|---|
| Word vectors (`ml/embed.py`) | Compare texts by meaning | Distilled from all-MiniLM-L6-v2 (Apache-2.0): every word piece was passed through the model once, reduced to 256 numbers with PCA. Common words count less |
| Industry model (`ml/industry.py`) | Pick one of 30 industries from a website | Logistic regression on sentence vectors + words, trained on 2,366 real homepages and 25,834 DBpedia company records |
| Niches (`ml/niches.py`) | Say exactly what the company does, and which words to search news with | 186 hand-written niches; the closest one to the company's own words (vectors), with a say for the industry model |
| Importance (`ml/importance.py`) | Put the news that matters first | Logistic regression with 10 facts (who, what, how close ...), trained on 381 records of 20 companies marked by an AI assistant |
| Company list (`ml/company_kb.py`) | Look a company up and find similar ones, offline | 27,673 active companies from DBpedia (CC BY-SA 3.0) |
| Story matcher (`ml/stories.py`) | Join reports of the same event | Meaning + shared names and numbers + at most 4 days apart |
| Fact check (`ml/ground.py`) | Catch invented numbers and names | Every number and name must be in the cited source |
| Subject check (`ml/subject.py`) | Decide if an item is about us, a competitor or the market | Decided from the source, never by a language model |
| Event reader (`ml/events.py`) | Name what a headline reports, for the explanation | About 40 kinds of events as rules over whole phrases, headline first. When no rule fits, a logistic regression on sentence vectors may answer, but only when it is sure |
| Click learning (`ml/learn.py`) | Rank what this user finds useful higher | One small logistic regression per company, at most 50 % influence |

## How good is the industry model?

Tested on 297 homepages of companies that were not used for training in any form (`ml/models/industry_scores.json`):

| | Right |
|---|---|
| First choice | **60 %** |
| In the top 3 | **80 %** |
| When it is at least 60 % sure (55 % of the sites) | 77 % |
| Matching the text with the industry description (baseline) | 42 % |
| Always the most common industry (baseline) | 3 % |

* The correct answers come from Wikipedia/DBpedia and are sometimes debatable. Many "mistakes" are close: restaurants / food, chemicals / manufacturing, online shopping / retail.
* It reads English. Websites in other languages were left out of training and testing.
* Accuracy grew with the number of homepages (670: 50 %, 1,203: 54 %, 2,366: 60 %; the test set grew too), so more data should still help.

## How good are the explanations?

The first version counted single words, so "layoffs as part of a cost-cutting exercise" was explained as a price change. Now the event, the part a company
plays in it (doer, buyer, shop, only quoted) and the distance to our own business are decided first, and every sentence follows from these.

Four blind tests, each with news of 5 companies that nobody had looked at before. An AI assistant marked each item first, then judged the old and the new
explanation in random order without labels. After each test the mistakes were used to improve the rules, so every test needed new companies:

| Test | Items | Old explanations right | New explanations right |
|---|---|---|---|
| 1 (Practo, Urban Company, Monzo, Ather Energy, Canva) | 100 | 51 % | 78 % |
| 2 (HubSpot, Policybazaar, boAt, CRED, Oatly) | 99 | 49 % | 61 % |
| 3 (Lenskart, Wise, Blue Tokai Coffee, Airbnb, Notion) | 80 | 68 % | 70 % |
| **4 (Mamaearth, Freshworks, Strava, Too Good To Go, Vahdam Teas), the version in use** | 82 | 73 % | **78 %** |

* In test 4 the explanations of items shown as important were right in 29 of 33 cases (before: 26).
* The gain differs a lot between companies, and test 4 alone is too small to prove it (10 explanations better, 6 worse). All four together: 59 % before, 71 % after.
* The trained part helps little: on 291 headlines that no rule could read it answered 30 and was right in 23 (20 exact answers, 14 right; 10 times only the topic, 9 right).
* These tests also showed that the *choice* of important news was poor: in test 4 only 5 of 33. The next part is about that.

## Does the important news come first?

Two causes were found. **The industry was too coarse or wrong:** the built-in list calls Lenskart a manufacturer, and Strava ("Games, toys & sports") got news about
mobile games. **The ranking counted shared words:** a review with the word "shopping" ranked like a new law, although 0 of 90 single reviews had been marked important.

Six companies nobody had looked at (Shiprocket, Deliveroo, Noise, Headspace, Trainline, RentoMojo) were scanned by the old and the new version on the same evening. An
AI assistant judged the mixed results without knowing which version chose them (`evals/ranking_test.json`):

| | Before | Now |
|---|---|---|
| Of the first 5 news items, really important | 6 of 30 (20 %) | 16 of 29 (**55 %**) |
| Of the first 10 | 9 of 60 (15 %) | 31 of 54 (**57 %**) |
| Competitors that really compete | 12 of 35 (34 %) | 16 of 28 (**57 %**) |
| Industry right, 26 other well-known companies | 21 | **24** (exact niche: 22) |

* Two of the six niches were wrong in this test: Noise (smart home instead of wearables) and RentoMojo (there was no niche for furniture rental; it was added afterwards).
* Also after the test, the age of a record got more weight in the order. On the same news 17 instead of 16 of the first 29 items are important; the table shows the
  tested version.
* On 317 websites of all kinds the niches do not improve the industry guess: 58 % first choice, 60 % for the industry model alone. They help for brands that sell to people.
* The importance model learned from one AI assistant's opinion of what matters to a founder. With each company left out of the training once, 53 % of the best five were
  right. A person's marks, and the Useful / Not useful buttons, should replace that opinion over time.
* News about the company itself ranks high, so a freshly listed company sees many reports about its own shares.

## Other settings that were measured

* **Relevance** (one of the facts behind the importance): adding meaning to word matching raised the agreement (AUC) with 162 earlier judgements from 0.65 to 0.74. Those
  judgements were made by a language model and the setting was chosen on the same 162 items, so this is a hint, not a proof. The page `/accuracy` measures it with human answers; until those exist it shows an AI assistant's marks, clearly named as such.
* **Same story:** on the demo data 30 reports were joined into 14 stories. Read by eye, one join looked wrong.

## Train it again

```bash
python ml_training/1_fetch_companies.py        # DBpedia facts, about 5 minutes
python ml_training/2_distill_word_vectors.py   # needs torch + transformers
python ml_training/3_fetch_homepages.py 330    # polite visits, robots.txt respected, 30 minutes or more
python ml_training/2b_word_weights.py
python ml_training/4_train_industry.py
python ml_training/5_build_company_list.py
python ml_training/6_fetch_headlines.py        # about 20 minutes, the same public news feed the app reads
python ml_training/7_train_events.py
python ml_training/8_train_importance.py       # prints the numbers for ml/importance.py
```
