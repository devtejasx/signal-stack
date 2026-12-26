"""Signal Stack's own machine-learning models. Everything here runs offline on numpy + scikit-learn: no AI service, no API key.

embed.py       sentence vectors (meaning, not only shared words)
industry.py    which industry a company belongs to, from its text
company_kb.py  built-in list of real companies: offline look-up and look-alike (competitor) search
subject.py     who a record is about (us, a competitor, or the market)
learn.py       learns from the Useful / Not useful buttons
"""
