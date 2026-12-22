"""SentiLite API: multinomial Naive Bayes text classifier (Flask + SQLite, pure Python).

Create labelled examples, train a classifier from them (Laplace smoothing, log
probabilities), then classify new text with per-label confidence and the words
that pushed the decision. Synthetic data only. AI-assisted practice project.
"""
import json
import math
import os
import re
import sqlite3
from collections import Counter
from flask import Flask, g, jsonify, request

WORD = re.compile(r"[a-z']+")


def words(text):
    return [w for w in WORD.findall(text.lower()) if len(w) > 1]


def train(examples):
    labels = Counter(l for _, l in examples)
    counts = {l: Counter() for l in labels}
    for text, l in examples:
        counts[l].update(words(text))
    vocab = {w for c in counts.values() for w in c}
    return {"labels": dict(labels), "counts": {l: dict(c) for l, c in counts.items()}, "vocab": len(vocab), "n": len(examples)}


def classify(model, text):
    ws = words(text)
    total = model["n"]
    logp = {}
    for l, n in model["labels"].items():
        c = model["counts"][l]
        denom = sum(c.values()) + model["vocab"]
        logp[l] = math.log(n / total) + sum(math.log((c.get(w, 0) + 1) / denom) for w in ws)
    m = max(logp.values())
    exp = {l: math.exp(v - m) for l, v in logp.items()}
    z = sum(exp.values())
    probs = {l: v / z for l, v in exp.items()}
    best = max(probs, key=probs.get)
    c_best = model["counts"][best]
    d_best = sum(c_best.values()) + model["vocab"]
    others = [l for l in probs if l != best]
    def lift(w):
        pb = (c_best.get(w, 0) + 1) / d_best
        po = sum((model["counts"][o].get(w, 0) + 1) / (sum(model["counts"][o].values()) + model["vocab"]) for o in others) / max(1, len(others))
        return math.log(pb / po)
    top = sorted(set(ws), key=lift, reverse=True)[:3]
    return best, probs, top


def create_app(db_path=None):
    app = Flask(__name__)
    app.config["DB_PATH"] = db_path or os.environ.get("SENTILITE_DB", "/tmp/sentilite.db")

    def db():
        if "db" not in g:
            g.db = sqlite3.connect(app.config["DB_PATH"])
            g.db.row_factory = sqlite3.Row
            g.db.executescript(
                "CREATE TABLE IF NOT EXISTS examples(id INTEGER PRIMARY KEY, text TEXT NOT NULL, label TEXT NOT NULL);"
                "CREATE TABLE IF NOT EXISTS models(id INTEGER PRIMARY KEY, body TEXT NOT NULL);")
        return g.db

    @app.teardown_appcontext
    def close(_e):
        c = g.pop("db", None)
        if c is not None:
            c.close()

    def err(m, code=400):
        return jsonify({"error": m}), code

    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok", "service": "sentilite-api"})

    @app.post("/api/examples")
    def add_examples():
        rows = request.get_json(silent=True)
        if not isinstance(rows, list) or not rows or len(rows) > 1000:
            return err("send a JSON list of 1-1000 examples")
        clean = []
        for i, r in enumerate(rows):
            if not isinstance(r, dict) or not all(isinstance(r.get(k), str) for k in ("text", "label")):
                return err(f"row {i}: text and label must be strings")
            t, l = r["text"].strip(), r["label"].strip().lower()
            if len(t) > 500 or not words(t) or not l or len(l) > 30:
                return err(f"row {i}: need text (max 500) and label (max 30)")
            clean.append((t, l))
        db().executemany("INSERT INTO examples(text,label) VALUES (?,?)", clean)
        db().commit()
        return jsonify({"inserted": len(clean)}), 201

    @app.post("/api/train")
    def do_train():
        ex = [(r["text"], r["label"]) for r in db().execute("SELECT text,label FROM examples")]
        if len({l for _, l in ex}) < 2 or len(ex) < 4:
            return err("need at least 4 examples with 2 labels", 409)
        model = train(ex)
        cur = db().execute("INSERT INTO models(body) VALUES (?)", (json.dumps(model),))
        db().commit()
        return jsonify({"model_id": cur.lastrowid, "examples": len(ex), "labels": model["labels"], "vocabulary": model["vocab"]}), 201

    @app.post("/api/classify")
    def do_classify():
        row = db().execute("SELECT * FROM models ORDER BY id DESC LIMIT 1").fetchone()
        if not row:
            return err("no model trained yet", 409)
        d = request.get_json(silent=True)
        if not isinstance(d, dict) or not isinstance(d.get("text"), str):
            return err("text must be a string")
        text = d["text"].strip()
        if not words(text):
            return err("text with at least one word required")
        label, probs, top = classify(json.loads(row["body"]), text)
        return jsonify({"label": label, "confidence": round(probs[label], 4),
                        "probabilities": {k: round(v, 4) for k, v in probs.items()}, "top_words": top})

    return app


app = create_app()

if __name__ == "__main__":
    app.run()
