"""Part A: feature engineering on cleaned orders (no scaling here; see docs/data_audit.md)."""
import numpy as np
import pandas as pd

MEMBERSHIP_ORDER = {"Basic": 0, "Silver": 1, "Gold": 2}

# Fixed category lists so a single order produces the same one-hot columns as the full table.
NOMINAL_CATEGORIES = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": ["North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"],
    "payment_mode": ["UPI", "Card", "Cash on Delivery", "Wallet"],
    "weather": ["Clear", "Rain"],
}

# Manually chosen distance bins (km); the last bin is open-ended so every row lands in a band.
DISTANCE_EDGES = [0, 2, 4, 6, 9, np.inf]
DISTANCE_LABELS = ["0-2km", "2-4km", "4-6km", "6-9km", "9km+"]


def _as_datetime(s):
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    try:
        return pd.to_datetime(s, format="%Y-%m-%d")      # orders_clean.csv stores ISO dates
    except ValueError:
        return pd.to_datetime(s, format="%d-%m-%Y")      # raw-style dates


def one_hot_columns():
    """Names of the one-hot columns build_features creates, in order."""
    return [f"{c}_{v}" for c, vals in NOMINAL_CATEGORIES.items() for v in vals]


def build_features(df):
    """Take cleaned orders and return a new DataFrame with engineered features.

    Adds: order_month, order_dayofweek (Mon=0), is_weekend, delay_min, delay_ratio,
    value_per_item, distance_band, membership_level_code and one-hot columns for
    city_tier, cuisine_category, payment_mode, weather. Original columns (incl.
    customer_id, order_id, refund_requested when present) are kept. Nothing is scaled.
    """
    out = df.copy()
    out["order_date"] = _as_datetime(out["order_date"])
    out["order_month"] = out["order_date"].dt.month
    out["order_dayofweek"] = out["order_date"].dt.dayofweek
    out["is_weekend"] = (out["order_dayofweek"] >= 5).astype(int)

    out["delay_min"] = out["actual_delivery_min"] - out["promised_eta_min"]
    out["delay_ratio"] = out["delay_min"] / out["promised_eta_min"]
    out["value_per_item"] = out["order_value_inr"] / out["items_count"]

    out["distance_band"] = pd.cut(out["delivery_distance_km"], bins=DISTANCE_EDGES,
                                  labels=DISTANCE_LABELS, include_lowest=True).astype(str)
    out["membership_level_code"] = out["membership_level"].map(MEMBERSHIP_ORDER)

    for col, cats in NOMINAL_CATEGORIES.items():
        cat = pd.Categorical(out[col], categories=cats)
        dummies = pd.get_dummies(cat, prefix=col, prefix_sep="_", dtype=int)
        dummies.index = out.index
        out = pd.concat([out, dummies], axis=1)
    return out
