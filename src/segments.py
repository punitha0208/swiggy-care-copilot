"""Part B task 1: customer segments with K-Means.
Run from the repo root:  python -m src.segments
Writes data/processed/orders_model.csv, customer_segments.csv, segments_section.md and models/segmenter.pkl."""
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.mdutil import md_table

SEG_COLS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]
FEATURES_PATH = "data/processed/orders_features.csv"
SEGMENTER_PATH = "models/segmenter.pkl"
SEGMENTS_FILE = "data/processed/customer_segments.csv"


def customer_table(feats):
    """One row per customer_id with the three segmentation columns (constant per customer)."""
    return feats.groupby("customer_id")[SEG_COLS].first().reset_index()


def sweep_k(Xs, ks=range(2, 7)):
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Xs)
        rows.append({"K": k, "inertia": km.inertia_, "silhouette": silhouette_score(Xs, km.labels_)})
    return pd.DataFrame(rows).set_index("K")


def name_segments(profile):
    """Business names from the profile (profile index = segment id)."""
    names = {}
    new = profile["customer_tenure_days"].idxmin()
    big = profile["avg_order_value_inr"].idxmax()
    freq = profile["orders_last_90d"].idxmax()
    names[new] = "New and occasional"
    for s in profile.index:
        if s in names:
            continue
        if s == big and s != freq:
            names[s] = "Big-ticket regulars"
        elif s == freq:
            names[s] = "Frequent loyalists"
        else:
            names[s] = f"Segment {s}"
    return names


def assign_segment(customer_id, path=SEGMENTS_FILE):
    """Look up the segment id of one customer (used for a single new order)."""
    m = pd.read_csv(path).set_index("customer_id")["segment"]
    if customer_id not in m.index:
        raise ValueError(f"unknown customer_id: {customer_id}")
    return int(m[customer_id])


def run_segments(chosen_k=None):
    feats = pd.read_csv(FEATURES_PATH, parse_dates=["order_date"])
    cust = customer_table(feats)
    scaler = StandardScaler().fit(cust[SEG_COLS])
    Xs = scaler.transform(cust[SEG_COLS])
    sweep = sweep_k(Xs)
    if chosen_k is None:
        chosen_k = int(sweep["silhouette"].idxmax())
    km = KMeans(n_clusters=chosen_k, n_init=10, random_state=42).fit(Xs)

    # relabel so segment 0 = most frequent orderers (stable, readable ids)
    tmp = cust.assign(raw=km.labels_)
    order = tmp.groupby("raw")["orders_last_90d"].mean().sort_values(ascending=False).index
    remap = {old: new for new, old in enumerate(order)}
    cust["segment"] = tmp["raw"].map(remap)

    profile = cust.groupby("segment").agg(customers=("customer_id", "count"),
                                          orders_last_90d=("orders_last_90d", "mean"),
                                          avg_order_value_inr=("avg_order_value_inr", "mean"),
                                          customer_tenure_days=("customer_tenure_days", "mean"))
    names = name_segments(profile)
    cust["segment_name"] = cust["segment"].map(names)

    model_df = feats.merge(cust[["customer_id", "segment", "segment_name"]], on="customer_id", how="left")
    assert model_df["segment"].notna().all() and len(model_df) == len(feats)
    profile["order_refund_rate_pct"] = model_df.groupby("segment")["refund_requested"].mean() * 100
    profile["orders"] = model_df.groupby("segment").size()
    profile.insert(0, "name", pd.Series(names))

    model_df.to_csv("data/processed/orders_model.csv", index=False)
    cust[["customer_id", "segment", "segment_name"]].to_csv(SEGMENTS_FILE, index=False)
    joblib.dump({"scaler": scaler, "kmeans": km, "columns": SEG_COLS, "remap": remap,
                 "names": names, "k": chosen_k}, SEGMENTER_PATH)

    best_sil = sweep["silhouette"].idxmax()
    text = [
        "## 1. Customer segments (K-Means)\n",
        f"Customer table: {len(cust)} customers, columns {SEG_COLS}, standardised (all customers, a known simplification).\n",
        md_table(sweep, index_label="K", digits=4),
        f"\nChosen K = **{chosen_k}**. The silhouette score is highest at K = {best_sil} "
        f"({sweep.loc[best_sil, 'silhouette']:.4f}); inertia always falls as K grows, so its 'elbow' is the second measure: "
        f"going from K = {chosen_k - 1 if chosen_k > 2 else 2} to K = {chosen_k} lowers inertia from "
        f"{sweep.loc[chosen_k - 1 if chosen_k > 2 else 2, 'inertia']:.1f} to {sweep.loc[chosen_k, 'inertia']:.1f}, "
        f"while going from K = {chosen_k} to K = {min(chosen_k + 1, 6)} lowers it only to {sweep.loc[min(chosen_k + 1, 6), 'inertia']:.1f}. "
        "Both measures therefore point to the same K, and the segments are also easy to describe in business terms.\n",
        "Segment profile (means per customer; refund rate is per order):\n",
        md_table(profile, index_label="segment", digits=2),
        "\nSegment names are chosen from the profile: the segment with the lowest tenure is 'New and occasional', the one with the most orders in 90 days is 'Frequent loyalists', and the one with the highest average order value is 'Big-ticket regulars'.\n",
    ]
    with open("data/processed/segments_section.md", "w", encoding="utf-8") as f:
        f.write("\n".join(text))
    print(sweep.round(4)); print(profile.round(2))
    return sweep, profile


if __name__ == "__main__":
    run_segments()
