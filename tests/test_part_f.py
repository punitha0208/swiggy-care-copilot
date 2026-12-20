"""Acceptance checks for Part F. Run after Parts A-E, make_api_log and build_readme:  python -m tests.test_part_f
(needs fastapi and httpx installed)"""
import json
import re

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app import app
from src.predict import REQUIRED_ORDER_FIELDS, predict_batch, predict_one


def main():
    c = TestClient(app)
    assert c.get("/health").json()["status"] == "ok"
    clean = pd.read_csv("data/processed/orders_clean.csv")
    row = json.loads(clean.head(1)[REQUIRED_ORDER_FIELDS].to_json(orient="records"))[0]
    r = c.post("/predict-risk", json=row); assert r.status_code == 200 and 0 <= r.json()["risk_probability"] <= 1
    assert {"risk_probability", "risk_threshold", "is_high_risk"} <= set(r.json())
    assert c.post("/predict-risk", json={**row, "city_tier": "Rural"}).status_code == 422
    assert c.post("/predict-risk", json={"order_id": "ORD000001"}).status_code == 422

    r = c.post("/triage", json={"text": "my order has not arrived and it is late"})
    assert r.status_code == 200 and r.json()["category"] == "late_delivery"
    assert c.post("/triage", json={"text": "  "}).status_code == 422 and c.post("/triage", json={}).status_code == 422

    r = c.post("/ask", json={"message": "How long does a card refund take?", "session_id": "t1"})
    assert r.status_code == 200 and {"answer", "trace"} <= set(r.json())
    assert c.post("/ask", json={"message": "hello"}).status_code == 422
    assert c.post("/ask", json={"message": "", "session_id": "t1"}).status_code == 422

    sample = clean.head(20)
    sample.to_csv("data/processed/_t.csv", index=False)
    batch = predict_batch("data/processed/_t.csv", "data/processed/_t_out.csv")
    one = np.array([predict_one(x[REQUIRED_ORDER_FIELDS].to_dict()) for _, x in sample.iterrows()])
    assert np.abs(one - batch["risk_probability"].to_numpy()).max() < 1e-9
    reread = pd.read_csv("data/processed/_t_out.csv")["risk_probability"].to_numpy()
    assert np.abs(reread - batch["risk_probability"].to_numpy()).max() < 1e-6
    import os
    os.remove("data/processed/_t.csv")
    os.remove("data/processed/_t_out.csv")

    log = open("docs/api_log.md", encoding="utf-8").read()
    for ep in ("/predict-risk", "/triage", "/ask"):
        n = len(re.findall(rf"#### POST {ep}, request", log))
        section = log.split(f"## POST {ep}", 1)[1].split("\n## ", 1)[0]
        assert n >= 3 and "INVALID" in section, ep

    assert "uvicorn app:app" in log and "ms" in log
    readme = open("README.md", encoding="utf-8").read()
    for h in ("Overview", "Setup", "How to reproduce", "Repository layout", "Versions used", "Results summary", "Model card",
              "Monitoring and retraining", "Versioning", "Responsible AI checklist"):
        assert re.search(rf"^## {h}\b", readme, re.M), h
    assert "(run `python -m src.build_readme`" not in readme and "(filled by" not in readme, "run python -m src.build_readme"
    print("Part F checks passed")
if __name__ == "__main__":
    main()