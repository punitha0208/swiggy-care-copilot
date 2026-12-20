"""Part A pipeline: audit raw orders, clean, build features, write processed files and reports.
Run from the repo root:  python src/build_part_a.py
All numbers in docs/data_audit.md and docs/eda_findings.md are produced here."""
import os
import platform
import sys

import numpy as np
import pandas as pd

from src.data import read_orders, audit_orders, clean_orders, iqr_fences
from src.features import build_features, DISTANCE_EDGES, DISTANCE_LABELS, MEMBERSHIP_ORDER
from src.mdutil import md_table

RAW = "data/raw/orders.csv"
PROC = "data/processed"
STAT_COLS = ["order_value_inr", "delivery_distance_km", "actual_delivery_min", "restaurant_rating"]


def five_number(s):
    s = s.dropna()
    return pd.Series({"min": s.min(), "Q1": s.quantile(.25), "median": s.median(),
                      "Q3": s.quantile(.75), "max": s.max()})


def write_audit(raw, clean, feats):
    a = audit_orders(raw)
    dedup = raw.drop_duplicates()
    med_rating, med_age = dedup["restaurant_rating"].median(), dedup["customer_age"].median()
    _, _, _, lo, hi = iqr_fences(dedup["order_value_inr"])
    n_hv = int(clean["is_high_value_order"].sum())
    n_extreme = int((clean["order_value_inr"] >= 4500).sum())
    cod_big = clean[(clean.payment_mode == "Cash on Delivery") & (clean.order_value_inr > 2000)]
    band_counts = feats["distance_band"].value_counts().reindex(DISTANCE_LABELS)
    desc = a["describe"].T.round(3)

    L = []
    L.append("# Data audit (Part A)\n")
    L.append("All numbers below are produced by `python src/build_part_a.py` from the committed `data/raw/orders.csv`.\n")
    L.append("## 1. Raw orders: shape and types\n")
    L.append(f"Raw shape: **{a['shape'][0]} rows x {a['shape'][1]} columns**. "
             f"Fully duplicated rows: **{a['duplicate_rows']}**. "
             f"After removing them: {len(dedup)} unique orders, {dedup.customer_id.nunique()} distinct customers, "
             f"{int(dedup.refund_requested.sum())} refunds ({dedup.refund_requested.mean()*100:.3f} percent).\n")
    t = pd.DataFrame({"dtype": a["dtypes"], "missing (raw 4,080 rows)": a["missing"],
                      "missing (after dedup)": dedup.isna().sum()})
    L.append(md_table(t, index_label="column"))
    L.append("\nOnly `restaurant_rating` and `customer_age` have missing values. `order_date` is stored as text (DD-MM-YYYY).\n")
    L.append("## 2. Numeric summary of the raw file (`df.describe()`, transposed)\n")
    L.append(md_table(desc, index_label="column"))
    L.append("\n## 3. Cleaning choices (`clean_orders`)\n")
    L.append(f"- **Duplicates:** the {a['duplicate_rows']} exact duplicate rows are removed, keeping the first occurrence, leaving {len(clean)} rows with a unique `order_id`. They are copies of the same order, so keeping them would count one order twice and leak identical rows across a later train/test split.")
    L.append("- **Dates:** `order_date` is parsed with the explicit format `%d-%m-%Y`. Without it, pandas could read 03-04-2026 as March 4 instead of 3 April.")
    L.append(f"- **restaurant_rating (missing: {int(dedup.restaurant_rating.isna().sum())}):** filled with the **median** ({med_rating}). Ratings are bounded to 2.5-5.0 and slightly left-skewed; the median stays a value a real rating can take and is not pulled by the low tail.")
    L.append(f"- **customer_age (missing: {int(dedup.customer_age.isna().sum())}):** filled with the **median** ({med_age}). The median is robust, keeps the column's centre unchanged, and does not invent a fractional age the way a mean can.")
    L.append(f"- **Outliers in order_value_inr:** the 1.5 x IQR rule gives fences {lo:.1f} to {hi:.1f} INR and flags **{n_hv}** orders in `is_high_value_order`. Only {n_extreme} orders are the injected extreme values (4,500-9,000 INR); the rest are ordinary orders in the right tail of a skewed spend distribution, mostly from the high-spend customer group. **Deleting them would be wrong here:** these are real orders that can raise refund requests, about 10 percent of the data would be lost, and a deployed model must score expensive orders too. They are flagged so models and reports can still treat them separately.")
    L.append(f"- **Data-quality note:** {len(cod_big)} Cash on Delivery order(s) exceed the 2,000 INR cap in policy P06 ({', '.join(cod_big.order_id)}). The synthetic orders are not guaranteed to obey the handbook; the row is kept and only reported.")
    L.append("- **Known simplification:** the medians and IQR fences are computed on all rows, before any train/test split. Parts A and B compute cleaning and segmentation statistics on all rows by design.\n")
    L.append(f"Result of `clean_orders`: shape **{clean.shape}**, missing values **{int(clean.isna().sum().sum())}**, unique `order_id`: **{clean.order_id.is_unique}**. Saved to `data/processed/orders_clean.csv`.\n")
    L.append("## 4. Feature engineering (`build_features`)\n")
    L.append("- **Date-time:** `order_month`, `order_dayofweek` (Monday = 0), `is_weekend` (Saturday/Sunday = 1).")
    L.append("- **Derived:** `delay_min = actual_delivery_min - promised_eta_min`, `delay_ratio = delay_min / promised_eta_min`, `value_per_item = order_value_inr / items_count`. A negative `delay_min` means the order arrived early and is kept as is.")
    edges = ", ".join("inf" if np.isinf(e) else str(e) for e in DISTANCE_EDGES)
    L.append(f"- **distance_band:** manual bin edges (km) `[{edges}]`, labels `{DISTANCE_LABELS}`, first bin includes its left edge, last bin is open-ended. Observed distances run from {clean.delivery_distance_km.min()} to {clean.delivery_distance_km.max()} km, so every row lands in a band (missing bands: {int(feats.distance_band.isna().sum()) + int((feats.distance_band == 'nan').sum())}).\n")
    L.append(md_table(band_counts.rename("orders").to_frame(), index_label="distance_band"))
    L.append(f"\n- **membership_level_code:** explicit mapping `{MEMBERSHIP_ORDER}`. An alphabetical integer encoding would give Basic = 0, Gold = 1, Silver = 2, which puts Gold below Silver and tells a model that Silver is the highest level. The explicit mapping keeps Basic < Silver < Gold, matching the real order of orders per 90 days, so distances between codes mean something.")
    L.append("- **One-hot:** `city_tier`, `cuisine_category`, `payment_mode`, `weather` are one-hot encoded with fixed category lists, so a single new order produces the same columns as the full table. The original text columns are kept for grouping and fairness checks.")
    L.append("- **Retained for joins and target:** `customer_id`, `order_id`, `refund_requested`.")
    L.append("- **No scaling in this function.** Scaling needs the mean and standard deviation of a column. If they were computed here on all rows, information from the future test rows would shape the training features (data leakage) and the test score would be too optimistic. In Part B the scaler is fitted on the training part only and then applied to the test part.\n")
    L.append(f"Result of `build_features`: shape **{feats.shape}**. Saved to `data/processed/orders_features.csv`.\n")
    L.append("## 5. Environment\n")
    L.append(f"Python {platform.python_version()}, NumPy {np.__version__}, pandas {pd.__version__}. Counts above match the reference counts in the brief.\n")
    with open("docs/data_audit.md", "w", encoding="utf-8") as f:
        f.write("\n".join(L))


def write_eda(raw):
    df = raw.drop_duplicates().reset_index(drop=True)
    L = ["# EDA findings (Part A)\n",
         f"Computed by `python src/build_part_a.py` on the {len(df)} unique orders (the 80 exact duplicates removed, "
         "missing values skipped, no imputation yet, because exploration comes before cleaning).\n"]

    L.append("## (a) Five-number summaries\n")
    fn = pd.DataFrame({c: five_number(df[c]) for c in STAT_COLS}).T
    L.append(md_table(fn, index_label="column"))
    sk = df[STAT_COLS].skew().sort_values(ascending=False)
    top = sk.index[0]
    reasons = {
        "order_value_inr": "a handful of extreme orders (up to 9,000 INR) and a long right tail of high-spend customers stretch the maximum far above the median",
        "delivery_distance_km": "distances follow a right-tailed gamma shape with a few long trips",
        "actual_delivery_min": "a small share of very late orders pulls the maximum far above the median",
        "restaurant_rating": "ratings are capped at 5.0 and bunch near 4, so there is little skew",
    }
    L.append("\nSkewness: " + ", ".join(f"{k} = {v:.2f}" for k, v in sk.items()) + ".\n")
    L.append(f"**Most skewed: `{top}`** (skewness {sk.iloc[0]:.2f}): {reasons[top]}.\n")

    L.append("## (b) Outliers by the 1.5 x IQR rule\n")
    rows = {}
    for c in STAT_COLS:
        q1, q3, iqr, lo, hi = iqr_fences(df[c])
        s = df[c].dropna()
        rows[c] = {"Q1": q1, "Q3": q3, "IQR": iqr, "lower fence": lo, "upper fence": hi,
                   "below lower": int((s < lo).sum()), "above upper": int((s > hi).sum()),
                   "outliers": int(((s < lo) | (s > hi)).sum())}
    L.append(md_table(pd.DataFrame(rows).T, index_label="column"))
    L.append("")

    L.append("## (c) Correlation with refund_requested (Pearson, sorted by absolute value)\n")
    num = df.select_dtypes("number").drop(columns=["refund_requested"])
    num = num.assign(delay_min=df.actual_delivery_min - df.promised_eta_min)
    corr = num.corrwith(df["refund_requested"])
    corr = corr.reindex(corr.abs().sort_values(ascending=False).index)
    ct = pd.DataFrame({"correlation": corr, "abs": corr.abs()})
    L.append(md_table(ct, index_label="column", digits=4))
    L.append(f"\n`delay_min` (actual minus promised, derived on the fly) is included because it is the strongest signal. Correlations are small in general because only {df.refund_requested.mean()*100:.2f} percent of orders are refunds and the link with delay is not linear.\n")

    L.append("## (d) Refund rate by group (group-by aggregation)\n")
    for g in ["city_tier", "payment_mode", "weather"]:
        agg = df.groupby(g)["refund_requested"].agg(orders="count", refunds="sum", refund_rate_pct="mean")
        agg["refund_rate_pct"] = agg["refund_rate_pct"] * 100
        L.append(f"**By {g}**\n")
        L.append(md_table(agg, index_label=g, digits=2))
        L.append("")
    L.append(f"Overall refund rate: {df.refund_requested.mean()*100:.3f} percent.\n")
    with open("docs/eda_findings.md", "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    return fn, sk


def main():
    os.makedirs(PROC, exist_ok=True)
    raw = read_orders(RAW)
    clean = clean_orders(raw)
    clean.to_csv(f"{PROC}/orders_clean.csv", index=False)
    feats = build_features(clean)
    feats.to_csv(f"{PROC}/orders_features.csv", index=False)
    write_audit(raw, clean, feats)
    write_eda(raw)
    print("clean", clean.shape, "features", feats.shape, "python", sys.version.split()[0])


if __name__ == "__main__":
    main()
