# SentiLite API

Text classifier service: Flask + SQLite, multinomial Naive Bayes written in pure Python (Laplace smoothing, log probabilities). Add labelled examples, train, classify new text with per-label probabilities and the words that drove the decision.

Built as a practice project for an AI internship application. AI-assisted, synthetic data only. Classic machine learning, not an LLM.

Endpoints: `GET /api/health`, `POST /api/examples`, `POST /api/train`, `POST /api/classify`.

Run: `pip install flask pytest && python -m pytest -q && python app.py`

On the free Vercel deploy the SQLite file is in `/tmp`, so data resets when the instance recycles.

## Check the demo

[Open the service health check](https://sentilite-api.vercel.app/api/health). Use fictional examples only. The hosted database is temporary.

Send text and labels as strings. The tokenizer needs at least one word of two or more characters. A punctuation-only example returns HTTP 400 without changing the training set.
