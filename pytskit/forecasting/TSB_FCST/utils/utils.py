"""Shared helpers for the forecasting module."""
from typing import Literal

import pandas as pd

# Number of time features for each pandas frequency alias
FREQ_MAP = {
    # Yearly
    'a': 1, 'y': 1, 'ys': 1,

    # Quarterly
    'q': 2, 'qs': 2, 'q-jan': 2, 'q-feb': 2, 'q-mar': 2, 'q-apr': 2,
    'q-may': 2, 'q-jun': 2, 'q-jul': 2, 'q-aug': 2,
    'q-sep': 2, 'q-oct': 2, 'q-nov': 2, 'q-dec': 2,

    # Monthly
    'm': 1, 'ms': 1,  # month-start too

    # Weekly (merge all week-based to 2 features)
    'w': 2, 'w-sun': 2, 'w-mon': 2, 'w-tue': 2, 'w-wed': 2,
    'w-thu': 2, 'w-fri': 2, 'w-sat': 2, 'biweekly': 2,

    # Daily
    'd': 3, 'b': 3,  # business day = daily

    # Hourly
    'h': 4,

    # Minute-level
    't': 5, 'min': 5, '1min': 5, '5min': 5, '7min': 5,
    '10min': 5, '15min': 5, '30min': 5,

    # Second-level
    's': 6, '1s': 6, '2s': 6, '4s': 6, '5s': 6, '10s': 6, '15s': 6, '30s': 6,

    # Sub-second
    'ms': 7, 'us': 7, 'µs': 7, 'ns': 7
}


def frequency_to_period(frequency):
    return FREQ_MAP.get(frequency.lower())


def long_to_wide(
    df: pd.DataFrame,
    id_col: str = "id",
    date_col: str = "date",
    feat_col: str = "cols",
    value_col: str = "data",
) -> pd.DataFrame:
    """
    Convert long format (id, date, feat, value) → wide format.
    """
    wide = df.pivot_table(
        index=[id_col, date_col],
        columns=feat_col,
        values=value_col,
    ).reset_index()

    wide.columns.name = None  # drop pivot index name
    return wide


def wide_to_long(
    df: pd.DataFrame,
    id_col: str = "id",
    date_col: str = "date",
    feat_col: str = "cols",
    value_col: str = "data",
) -> pd.DataFrame:
    """
    Convert wide format (id, date, feat1, feat2, …) → long format.
    """
    long = df.melt(
        id_vars=[id_col, date_col],
        var_name=feat_col,
        value_name=value_col,
    ).sort_values([id_col, date_col, feat_col]).reset_index(drop=True)

    return long


def detect_format(
    df: pd.DataFrame,
    id_col: str = "id",
    date_col: str = "date",
    feat_col: str = "cols",
    value_col: str = "data",
) -> Literal["long", "wide"]:
    """
    Detect whether a DataFrame is in long or wide format.
    """
    cols = set(df.columns)

    # Long format → must have feat_col and value_col
    if feat_col in cols and value_col in cols:
        return "long"

    # Wide format → multiple feature columns beyond id/date
    feature_candidates = [c for c in df.columns if c not in {id_col, date_col}]
    if feature_candidates:
        return "wide"

    raise ValueError("Could not determine format (no feature/value columns found).")
