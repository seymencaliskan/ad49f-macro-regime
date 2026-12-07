"""Download and cache raw data.

Run on a machine that can reach api.stlouisfed.org and Yahoo Finance:
    python scripts/download_data.py
Everything is written to data/raw/ as CSV so the rest of the pipeline is offline and reproducible.
"""
from __future__ import annotations

import os
import time

import pandas as pd
import requests

from .config import ASSETS, CASH_SERIES, MACRO_SERIES, MARKET_SERIES, PEERS, RAW_DIR

FRED_URL = "https://api.stlouisfed.org/fred/series/observations"


def _api_key() -> str:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    key = os.environ.get("FRED_API_KEY")
    if not key:
        raise RuntimeError("Set FRED_API_KEY in .env (see .env.example)")
    return key


def _get_observations(series_id: str, all_vintages: bool) -> pd.DataFrame:
    """Return FRED/ALFRED observations. With all_vintages=True every (date, value) row carries the
    real-time window [realtime_start, realtime_end] during which that value was the published one."""
    params = {"series_id": series_id, "api_key": _api_key(), "file_type": "json", "limit": 100000}
    if all_vintages:
        params |= {"realtime_start": "1776-07-04", "realtime_end": "9999-12-31"}
    rows, offset = [], 0
    while True:
        r = requests.get(FRED_URL, params=params | {"offset": offset}, timeout=60)
        r.raise_for_status()
        js = r.json()
        rows += js["observations"]
        offset += len(js["observations"])
        if offset >= int(js["count"]) or not js["observations"]:
            break
        time.sleep(0.5)
    df = pd.DataFrame(rows)
    df["value"] = pd.to_numeric(df["value"].replace(".", None), errors="coerce")
    return df


def download_fred(out_dir=RAW_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for sid in list(MARKET_SERIES) + [CASH_SERIES]:
        df = _get_observations(sid, all_vintages=False)[["date", "value"]]
        df.to_csv(out_dir / f"{sid}.csv", index=False)
        print(f"{sid}: {len(df)} rows")
    for sid in MACRO_SERIES:
        df = _get_observations(sid, all_vintages=True)[["date", "value", "realtime_start", "realtime_end"]]
        df.to_csv(out_dir / f"{sid}_vintages.csv", index=False)
        print(f"{sid} vintages: {len(df)} rows, first vintage {df['realtime_start'].min()}")
        # current (latest) values, used only as a documented fallback before ALFRED coverage begins
        cur = _get_observations(sid, all_vintages=False)[["date", "value"]]
        cur.to_csv(out_dir / f"{sid}_latest.csv", index=False)


def download_prices(out_dir=RAW_DIR, start="2002-01-01", end=None, retries=5,
                    tickers=None, filename="prices.csv", min_rows=1000) -> None:
    """One ticker at a time with retries: a combined request can silently return an empty column."""
    import yfinance as yf
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = {}
    for t in (tickers or ASSETS):
        for attempt in range(retries):
            df = yf.download(t, start=start, end=end, auto_adjust=True, progress=False,
                             multi_level_index=False)
            if df is not None and len(df) and df["Close"].notna().sum() > min_rows:
                cols[t] = df["Close"]
                break
            time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError(f"Yahoo download failed for {t}")
    px = pd.DataFrame(cols)
    px.index.name = "date"
    px.to_csv(out_dir / filename)
    print(f"prices: {px.shape}, {px.index.min().date()} - {px.index.max().date()}")
    print(px.notna().sum().to_string())


# ---------------------------------------------------------------- loaders (offline)

def load_market(raw_dir=RAW_DIR) -> pd.DataFrame:
    """Daily market indicators (curve, vix, credit) and the T-bill rate, forward-filled over holidays."""
    cols = {}
    for sid, name in list(MARKET_SERIES.items()) + [(CASH_SERIES, "tbill")]:
        s = pd.read_csv(raw_dir / f"{sid}.csv", parse_dates=["date"]).set_index("date")["value"]
        cols[name] = s
    return pd.DataFrame(cols).sort_index()


def load_vintages(raw_dir=RAW_DIR) -> dict[str, pd.DataFrame]:
    out = {}
    for sid in MACRO_SERIES:
        v = pd.read_csv(raw_dir / f"{sid}_vintages.csv", parse_dates=["date", "realtime_start"])
        # FRED encodes "still current" as 9999-12-31, which is outside the pandas timestamp range
        v["realtime_end"] = pd.to_datetime(v["realtime_end"].replace("9999-12-31", "2262-04-11"))
        latest_path = raw_dir / f"{sid}_latest.csv"
        latest = pd.read_csv(latest_path, parse_dates=["date"]) if latest_path.exists() else None
        out[sid] = (v.dropna(subset=["value"]), latest)
    return out


def download_peers(out_dir=RAW_DIR) -> None:
    download_prices(out_dir, start="2004-01-01", tickers=list(PEERS), filename="peers.csv", min_rows=500)


def load_peers(raw_dir=RAW_DIR) -> pd.DataFrame:
    return pd.read_csv(raw_dir / "peers.csv", parse_dates=["date"]).set_index("date").sort_index()


def load_prices(raw_dir=RAW_DIR) -> pd.DataFrame:
    return pd.read_csv(raw_dir / "prices.csv", parse_dates=["date"]).set_index("date").sort_index()
