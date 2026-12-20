"""Parts B and F: load models and predict refund risk for one order or a whole file."""
import functools

import joblib
import numpy as np
import pandas as pd

from src.features import build_features, one_hot_columns

RISK_THRESHOLD = 0.2  # set by src/train.py (cheapest threshold in the cost table)

MODEL_FILES = {"v1": "models/model_v1.pkl", "v2": "models/model_v2.pkl"}
SEGMENTER_PATH = "models/segmenter.pkl"
SEGMENTS_FILE = "data/processed/customer_segments.csv"

BASE_FEATURES = ["order_hour", "items_count", "order_value_inr", "delivery_distance_km", "promised_eta_min",
                 "actual_delivery_min", "restaurant_rating", "customer_age", "customer_tenure_days",
                 "orders_last_90d", "avg_order_value_inr", "order_month", "order_dayofweek", "is_weekend",
                 "delay_min", "delay_ratio", "value_per_item", "membership_level_code"]

# columns of a cleaned order that the caller must supply (everything except refund_requested
# and is_high_value_order, which is not a model input)
REQUIRED_ORDER_FIELDS = ["order_id", "customer_id", "order_date", "order_hour", "city", "city_tier",
                         "cuisine_category", "membership_level", "payment_mode", "weather", "items_count",
                         "order_value_inr", "delivery_distance_km", "promised_eta_min", "actual_delivery_min",
                         "restaurant_rating", "customer_age", "customer_tenure_days", "orders_last_90d",
                         "avg_order_value_inr"]


@functools.lru_cache(maxsize=None)
def _segment_k():
    return int(joblib.load(SEGMENTER_PATH)["k"])


@functools.lru_cache(maxsize=None)
def _segment_map():
    return pd.read_csv(SEGMENTS_FILE).set_index("customer_id")["segment"].to_dict()


def feature_columns(k=None):
    """Exact model input columns, in order."""
    k = _segment_k() if k is None else k
    return BASE_FEATURES + one_hot_columns() + [f"segment_{i}" for i in range(k)]


def to_model_matrix(df, k=None):
    """From a feature table that has a 'segment' column, return the float model matrix."""
    k = _segment_k() if k is None else k
    out = df.copy()
    for i in range(k):
        out[f"segment_{i}"] = (out["segment"] == i).astype(int)
    return out[feature_columns(k)].astype(float)


def load_model(version="v2"):
    """Load model_v1.pkl or model_v2.pkl (pass 'v1' or 'v2')."""
    if version not in MODEL_FILES:
        raise ValueError(f"unknown model version {version!r}; use one of {list(MODEL_FILES)}")
    return joblib.load(MODEL_FILES[version])


@functools.lru_cache(maxsize=None)
def _cached_model(version):
    return load_model(version)


def _prepare(orders_df):
    missing = [c for c in REQUIRED_ORDER_FIELDS if c not in orders_df.columns]
    if missing:
        raise ValueError(f"missing order fields: {missing}")
    if orders_df[REQUIRED_ORDER_FIELDS].isna().any().any():
        raise ValueError("order fields must not contain missing values")
    seg = _segment_map()
    unknown = sorted(set(orders_df["customer_id"]) - set(seg))
    if unknown:
        raise ValueError(f"unknown customer_id: {unknown[:3]}")
    feats = build_features(orders_df)
    feats["segment"] = feats["customer_id"].map(seg)
    return to_model_matrix(feats)


def predict_one(order_dict, version="v2"):
    """Risk probability (float) for one cleaned order given as a dict."""
    X = _prepare(pd.DataFrame([order_dict]))
    return float(_cached_model(version).predict_proba(X)[:, 1][0])


def predict_batch(input_csv, output_csv, version="v2"):
    """Score every row of a CSV of cleaned orders; write order_id, risk_probability, risk_flag.
    Returns the same table as a DataFrame."""
    df = pd.read_csv(input_csv)
    X = _prepare(df)
    proba = _cached_model(version).predict_proba(X)[:, 1]
    out = pd.DataFrame({"order_id": df["order_id"].values, "risk_probability": proba,
                        "risk_flag": proba >= RISK_THRESHOLD})
    out.to_csv(output_csv, index=False)
    return out
