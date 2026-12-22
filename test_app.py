import pytest
from app import create_app, train, classify, words

DATA = [
    ("i love this great product", "positive"), ("excellent quality and fast delivery", "positive"),
    ("really happy with it, wonderful", "positive"), ("great value, love it", "positive"),
    ("terrible product, broke quickly", "negative"), ("awful quality and slow delivery", "negative"),
    ("really disappointed, worst purchase", "negative"), ("bad value, hate it", "negative"),
]


@pytest.fixture()
def c(tmp_path):
    return create_app(str(tmp_path / "t.db")).test_client()


def loaded(c):
    c.post("/api/examples", json=[{"text": t, "label": l} for t, l in DATA])
    return c.post("/api/train")


def test_health(c):
    assert c.get("/api/health").get_json()["status"] == "ok"


def test_words():
    assert words("It's GREAT!!") == ["it's", "great"]


def test_train_counts():
    m = train(DATA)
    assert m["n"] == 8 and m["labels"] == {"positive": 4, "negative": 4}


def test_classify_unit():
    m = train(DATA)
    assert classify(m, "great love excellent")[0] == "positive"
    assert classify(m, "awful terrible worst")[0] == "negative"


def test_api_flow(c):
    r = loaded(c)
    assert r.status_code == 201 and r.get_json()["examples"] == 8
    out = c.post("/api/classify", json={"text": "wonderful and great"}).get_json()
    assert out["label"] == "positive" and abs(sum(out["probabilities"].values()) - 1) < 1e-3
    assert out["top_words"]


def test_untrained_and_not_enough(c):
    assert c.post("/api/classify", json={"text": "hi there"}).status_code == 409
    assert c.post("/api/train").status_code == 409


def test_validation(c):
    assert c.post("/api/examples", json=[]).status_code == 400
    assert c.post("/api/examples", json=[{"text": "", "label": "x"}]).status_code == 400
    loaded(c)
    assert c.post("/api/classify", json={"text": "!!!"}).status_code == 400


def test_unseen_words_still_work(c):
    loaded(c)
    assert c.post("/api/classify", json={"text": "zzzz qqqq"}).status_code == 200


def test_training_and_classification_require_real_text(c):
    for row in [{"text": None, "label": "ok"}, {"text": "good", "label": 42},
                {"text": "!!!", "label": "no"}]:
        assert c.post("/api/examples", json=[row]).status_code == 400
    assert loaded(c).get_json()["examples"] == len(DATA)
    for payload in [["text"], {"text": None}, {"text": ["great"]}]:
        assert c.post("/api/classify", json=payload).status_code == 400
