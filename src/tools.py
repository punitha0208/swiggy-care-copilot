"""Part E: the four agent tools. Each is a plain function that returns a dictionary."""
import functools
import re

import pandas as pd

from src.rag import retrieve

ORDERS_PATH = "data/processed/orders_clean.csv"
ORDER_ID_PATTERN = re.compile(r"ORD\d{6}")


@functools.lru_cache(maxsize=None)
def _orders():
    return pd.read_csv(ORDERS_PATH).set_index("order_id")


def _lookup(order_id):
    """Return (row, None) or (None, error_dict)."""
    if not isinstance(order_id, str) or not ORDER_ID_PATTERN.fullmatch(order_id):
        return None, {"error": f"malformed order ID {order_id!r}: expected ORD followed by exactly six digits"}
    df = _orders()
    if order_id not in df.index:
        return None, {"error": f"order {order_id} not found"}
    return df.loc[order_id], None


def get_order_details(order_id):
    """Look up an order in data/processed/orders_clean.csv.
    Returns order_id, city, payment_mode, promised_eta_min, actual_delivery_min, delay_min, order_value_inr and
    membership_level, or {"error": ...} when the ID is malformed or not found."""
    row, err = _lookup(order_id)
    if err:
        return err
    return {"order_id": order_id, "city": row["city"], "payment_mode": row["payment_mode"],
            "promised_eta_min": int(row["promised_eta_min"]), "actual_delivery_min": int(row["actual_delivery_min"]),
            "delay_min": int(row["actual_delivery_min"] - row["promised_eta_min"]),
            "order_value_inr": int(row["order_value_inr"]), "membership_level": row["membership_level"]}


def check_delay_compensation(order_id):
    """Apply policy P01 exactly: delay of 60+ minutes -> INR 100, 30+ minutes -> INR 50, otherwise INR 0.
    Returns order_id, delay_min, compensation_inr, policy_id (or {"error": ...})."""
    d = get_order_details(order_id)
    if "error" in d:
        return d
    delay = d["delay_min"]
    amount = 100 if delay >= 60 else 50 if delay >= 30 else 0
    return {"order_id": order_id, "delay_min": delay, "compensation_inr": amount, "policy_id": "P01"}


def predict_refund_risk(order_id):
    """Score the order with models/model_v2.pkl using the Part A features.
    Returns order_id, risk_probability, threshold, is_high_risk (probability >= RISK_THRESHOLD)."""
    row, err = _lookup(order_id)
    if err:
        return err
    from src import predict
    order = row.drop(["refund_requested", "is_high_value_order"], errors="ignore").to_dict()
    order["order_id"] = order_id
    p = predict.predict_one(order, version="v2")
    return {"order_id": order_id, "risk_probability": round(p, 4), "threshold": predict.RISK_THRESHOLD,
            "is_high_risk": bool(p >= predict.RISK_THRESHOLD)}


def search_policy(query):
    """Part D retrieval: the top-3 policy chunks for the query as {"results": [{chunk_id, text, score}, ...]}."""
    return {"results": retrieve(query, k=3)}
