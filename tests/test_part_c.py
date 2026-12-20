"""Acceptance checks for Part C. Run after python -m src.train_text:  python -m tests.test_part_c"""
import math
import re
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from src.text import clean_text, classify_ticket, tfidf_manual, CATEGORIES
import joblib


def main():
    df = pd.read_csv("data/raw/tickets.csv")
    for s in df.ticket_text:                                   # all 900 tickets
        out = " ".join(clean_text(s))
        assert not re.search(r"http|www|@|#|\d|[^a-z ]|\bord\b", out), (s, out)

    corpus = [["refund", "late", "refund"], ["late", "food"], ["app", "crash"]]
    assert abs(tfidf_manual(corpus, 0, "refund") - (2 / 3) * math.log(3 / 1)) < 1e-9
    assert abs(tfidf_manual(corpus, 1, "late") - (1 / 2) * math.log(3 / 2)) < 1e-9

    pipe = joblib.load("models/ticket_tfidf_v1.pkl")
    _, te = train_test_split(df, test_size=0.2, stratify=df.category, random_state=42)
    assert te.category.value_counts().eq(30).all()
    mf1 = f1_score(te.category, pipe.predict(te.ticket_text), average="macro")
    assert mf1 >= 0.85, mf1

    cat, conf = classify_ticket("my order has not arrived and it is late")
    assert cat == "late_delivery" and 0 <= conf <= 1 and cat in CATEGORIES, (cat, conf)
    report = open("docs/text_report.md", encoding="utf-8").read()
    assert "SMOKE-TEST" not in report and "Classifier 2" in report
    print(f"Part C checks passed (TF-IDF macro-F1 {mf1:.4f})")


if __name__ == "__main__":
    main()
