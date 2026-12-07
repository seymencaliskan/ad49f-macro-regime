"""Point-in-time feature panel.

Row t of the panel contains ONLY information that was public on decision date t (a month-end):
  * market series: last value on or before t
  * macro series: the ALFRED vintage that was current on t (so publication delays and later
    revisions are respected). Before ALFRED coverage starts we fall back to today's values with a
    conservative 1-month publication lag, and flag those rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import MACRO_SERIES

FALLBACK_LAG_MONTHS = 1  # at the end of month m we only allow observations of month m-1 or earlier


def month_ends(start: str, end: str) -> pd.DatetimeIndex:
    return pd.date_range(start, end, freq="ME")


def vintage_as_of(vintages: pd.DataFrame, d: pd.Timestamp) -> pd.Series:
    """The series exactly as it was published on date d (indexed by observation date)."""
    m = (vintages["realtime_start"] <= d) & (vintages["realtime_end"] >= d)
    s = vintages.loc[m].set_index("date")["value"].sort_index()
    return s[~s.index.duplicated(keep="last")]


def fallback_as_of(latest: pd.DataFrame, d: pd.Timestamp) -> pd.Series:
    cutoff = pd.Timestamp(d.year, d.month, 1) - pd.DateOffset(months=FALLBACK_LAG_MONTHS)
    s = latest.set_index("date")["value"].sort_index()
    return s[s.index <= cutoff]


def _transform(name: str, s: pd.Series) -> float:
    s = s.dropna()
    if s.empty:
        return np.nan
    last_date = s.index[-1]
    if name in ("cpi_yoy", "indpro_yoy"):
        prev = s.get(last_date - pd.DateOffset(months=12))
        return np.nan if prev is None or prev == 0 else 100 * (s.iloc[-1] / prev - 1)
    if name == "unrate_3m":
        prev = s.get(last_date - pd.DateOffset(months=3))
        return np.nan if prev is None else s.iloc[-1] - prev
    raise KeyError(name)


def build_panel(market: pd.DataFrame, vintages: dict, start: str, end: str) -> pd.DataFrame:
    """Monthly decision-date panel with raw (un-standardised) features plus diagnostics columns."""
    dates = month_ends(start, end)
    mkt = market[["curve", "vix", "credit"]].sort_index().ffill()
    rows = []
    for d in dates:
        row = {"date": d}
        avail = mkt.loc[:d]
        for c in ["curve", "vix", "credit"]:
            row[c] = avail[c].dropna().iloc[-1] if avail[c].notna().any() else np.nan
        for sid, name in MACRO_SERIES.items():
            v, latest = vintages[sid]
            s = vintage_as_of(v, d)
            used_fallback = s.empty
            if used_fallback and latest is not None:
                s = fallback_as_of(latest, d)
            row[name] = _transform(name, s)
            row[f"{name}_obs"] = s.index[-1] if len(s) else pd.NaT  # which month the value refers to
            row[f"{name}_fallback"] = used_fallback
        rows.append(row)
    return pd.DataFrame(rows).set_index("date")


def expanding_zscore(X: pd.DataFrame, upto: pd.Timestamp) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Standardise with mean/std computed ONLY from rows <= upto (no look-ahead)."""
    hist = X.loc[:upto]
    mu, sd = hist.mean(), hist.std(ddof=0).replace(0, 1.0)
    return (hist - mu) / sd, mu, sd
