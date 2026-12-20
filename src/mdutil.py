"""Tiny helpers for writing Markdown reports from code (no extra dependencies)."""
import numpy as np
import pandas as pd


def _fmt(v, digits):
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return "NaN"
        return f"{v:.{digits}f}".rstrip("0").rstrip(".") if digits is not None else str(v)
    return str(v)


def md_table(df, index=True, digits=3, index_label=None):
    """Render a DataFrame as a GitHub-flavoured Markdown table."""
    d = df.reset_index() if index else df.copy()
    if index and index_label:
        d = d.rename(columns={d.columns[0]: index_label})
    head = "| " + " | ".join(str(c) for c in d.columns) + " |"
    sep = "| " + " | ".join("---" for _ in d.columns) + " |"
    rows = ["| " + " | ".join(_fmt(v, digits) for v in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join([head, sep] + rows)


def update_summary(section, values, path="data/processed/metrics_summary.json"):
    """Merge one Part's key numbers into a JSON file that src/build_readme.py turns into the README tables."""
    import json
    import os
    data = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    data[section] = values
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, default=float)
