# The built-in machine-learning models

Signal Stack works without any AI service. These models ship with the project (about 15 MB) and run on numpy and scikit-learn.

| Model | Job | How it was made |
|---|---|---|
| Word vectors (`ml/embed.py`) | Compare texts by meaning | Distilled from all-MiniLM-L6-v2 (Apache-2.0): every word piece was passed through the model once, reduced to 256 numbers with PCA. Common words count less |
| Industry model (`ml/industry.py`) | Pick one of 30 industries from a website | Logistic regression on sentence vectors + words, trained on 2,366 real homepages and 25,834 DBpedia company records |
| Company list (`ml/company_kb.py`) | Look a company up and find similar ones, offline | 27,673 active companies from DBpedia (CC BY-SA 3.0) |
| Story matcher (`ml/stories.py`) | Join reports of the same event | Meaning + shared names and numbers + at most 4 days apart |
| Fact check (`ml/ground.py`) | Catch invented numbers and names | Every number and name must be in the cited source |
| Subject check (`ml/subject.py`) | Decide if an item is about us, a competitor or the market | Decided from the source, never by a language model |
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

## Other settings that were measured

* **Importance:** adding meaning to word matching raised the agreement (AUC) with 162 earlier judgements from 0.65 to 0.74. Those judgements were made by a
  language model and the setting was chosen on the same 162 items, so this is a hint, not a proof. The page `/accuracy` measures it with human answers; until those exist it shows an AI assistant's marks, clearly named as such.
* **Same story:** on the demo data 30 reports were joined into 14 stories. Read by eye, one join looked wrong.

## Train it again

```bash
python ml_training/1_fetch_companies.py        # DBpedia facts, about 5 minutes
python ml_training/2_distill_word_vectors.py   # needs torch + transformers
python ml_training/3_fetch_homepages.py 330    # polite visits, robots.txt respected, 30 minutes or more
python ml_training/2b_word_weights.py
python ml_training/4_train_industry.py
python ml_training/5_build_company_list.py
```
