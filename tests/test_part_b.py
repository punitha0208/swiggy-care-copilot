"""Acceptance checks for Part B. Run after python -m src.segments and python -m src.train:  python -m tests.test_part_b"""
import re
import numpy as np
import pandas as pd
from src.predict import RISK_THRESHOLD, load_model, predict_batch, predict_one, REQUIRED_ORDER_FIELDS


def main():
    seg = pd.read_csv("data/processed/customer_segments.csv")
    assert len(seg) == 1048 and {"customer_id", "segment"} <= set(seg.columns)
    om = pd.read_csv("data/processed/orders_model.csv")
    assert len(om) == 4000 and "segment" in om.columns and om.segment.notna().all()

    for v in ("v1", "v2"):
        assert hasattr(load_model(v), "predict_proba")
    reg = open("models/model_registry.md", encoding="utf-8").read()
    assert "model_v1.pkl" in reg and "model_v2.pkl" in reg

    report = open("docs/modelling_report.md", encoding="utf-8").read()
    assert "SMOKE-TEST" not in report
    sec6 = report.split("## 6.")[1].split("## 7.")[0]
    rows = [r.split("|")[1:-1] for r in sec6.splitlines() if re.match(r"\| 0\.\d", r)]
    costs = {float(r[0]): float(r[-1]) for r in rows}
    assert RISK_THRESHOLD == min(costs, key=costs.get), (RISK_THRESHOLD, costs)

    clean = pd.read_csv("data/processed/orders_clean.csv").head(20)
    clean.to_csv("data/processed/_test_in.csv", index=False)
    batch = predict_batch("data/processed/_test_in.csv", "data/processed/_test_out.csv")
    one = np.array([predict_one(r[REQUIRED_ORDER_FIELDS].to_dict()) for _, r in clean.iterrows()])
    assert np.abs(one - batch["risk_probability"].to_numpy()).max() < 1e-9
    import os; os.remove("data/processed/_test_in.csv"); os.remove("data/processed/_test_out.csv")
    print("Part B checks passed")


if __name__ == "__main__":
    main()
