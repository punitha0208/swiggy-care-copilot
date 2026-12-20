"""Acceptance checks for Part A. Run from the repo root:  python -m tests.test_part_a"""
import pandas as pd
from src.data import read_orders, audit_orders, clean_orders
from src.features import build_features, DISTANCE_LABELS


def main():
    raw = read_orders("data/raw/orders.csv")
    a = audit_orders(raw)
    assert a["shape"] == (4080, 21) and a["duplicate_rows"] == 80
    assert a["missing"]["restaurant_rating"] == 169 and a["missing"]["customer_age"] == 195

    clean = clean_orders(raw)
    assert len(clean) == 4000 and clean.isna().sum().sum() == 0 and clean.order_id.is_unique
    assert pd.api.types.is_datetime64_any_dtype(clean.order_date)
    assert clean.is_high_value_order.dtype == bool and 400 <= clean.is_high_value_order.sum() <= 420

    f = build_features(clean)
    needed = ["order_month", "order_dayofweek", "is_weekend", "delay_min", "delay_ratio", "value_per_item",
              "distance_band", "membership_level_code", "customer_id", "order_id", "refund_requested",
              "city_tier_Metro", "city_tier_Tier-2", "weather_Rain", "payment_mode_Wallet",
              "cuisine_category_Biryani"]
    assert all(c in f.columns for c in needed)
    assert f.distance_band.isin(DISTANCE_LABELS).all()
    m = f.groupby("membership_level").membership_level_code.first()
    assert m["Basic"] < m["Silver"] < m["Gold"]
    one = build_features(clean.head(1))                      # single-order path used later by predict_one
    assert list(one.columns) == list(f.columns)
    print("Part A checks passed")


if __name__ == "__main__":
    main()
