"""Part A: reading, auditing and cleaning the raw order and ticket data."""
import pandas as pd

DATE_FORMAT = "%d-%m-%Y"          # order_date in the raw file is DD-MM-YYYY text
FILL_COLUMNS = ["restaurant_rating", "customer_age"]


def read_orders(path):
    """Read orders.csv exactly as stored (no parsing, no cleaning)."""
    return pd.read_csv(path)


def read_tickets(path):
    """Read tickets.csv exactly as stored."""
    return pd.read_csv(path)


def read_clean_orders(path="data/processed/orders_clean.csv"):
    """Read orders_clean.csv back with order_date as a real datetime column."""
    return pd.read_csv(path, parse_dates=["order_date"])


def audit_orders(df):
    """Return shape, dtypes, missing counts, fully duplicated row count and describe()."""
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "duplicate_rows": int(df.duplicated().sum()),
        "describe": df.describe(),
    }


def iqr_fences(series, k=1.5):
    """Return (Q1, Q3, IQR, lower fence, upper fence) using the k x IQR rule."""
    s = series.dropna()
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return q1, q3, iqr, q1 - k * iqr, q3 + k * iqr


def clean_orders(df):
    """Clean raw orders.

    1. drop exact duplicate rows (keep first)
    2. parse order_date with the explicit format DD-MM-YYYY
    3. fill missing restaurant_rating and customer_age with the column MEDIAN
    4. add boolean is_high_value_order (1.5 x IQR rule on order_value_inr); rows are flagged, never deleted
    Returns a new DataFrame; the input is not modified.
    """
    out = df.drop_duplicates(keep="first").reset_index(drop=True).copy()
    out["order_date"] = pd.to_datetime(out["order_date"], format=DATE_FORMAT)
    for col in FILL_COLUMNS:
        out[col] = out[col].fillna(out[col].median())
    _, _, _, lo, hi = iqr_fences(out["order_value_inr"])
    out["is_high_value_order"] = (out["order_value_inr"] < lo) | (out["order_value_inr"] > hi)
    return out
