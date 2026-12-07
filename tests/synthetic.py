"""Small synthetic data set in exactly the same CSV formats as the real download, so the whole
pipeline and the look-ahead tests run offline."""
import numpy as np
import pandas as pd


def write_synthetic(raw_dir, seed=0, start="1989-01-01", end="2025-12-31"):
    rng = np.random.default_rng(seed)
    raw_dir.mkdir(parents=True, exist_ok=True)
    days = pd.bdate_range(start, end)
    n = len(days)
    # persistent latent "stress" state
    stress = (pd.Series(rng.standard_normal(n)).rolling(250, min_periods=1).mean().values > 0.05)
    vix = 15 + 15 * stress + rng.normal(0, 2, n)
    credit = 2 + 1.5 * stress + rng.normal(0, 0.1, n)
    curve = 1.5 - 1.0 * stress + rng.normal(0, 0.2, n)
    tbill = np.clip(3 + np.cumsum(rng.normal(0, 0.01, n)), 0, None)
    for sid, v in {"VIXCLS": vix, "BAA10Y": credit, "T10Y3M": curve, "DTB3": tbill}.items():
        pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "value": np.round(v, 3)}).to_csv(
            raw_dir / f"{sid}.csv", index=False)
    # macro series: monthly obs, first release 15 days after month end, revised once a month later
    months = pd.date_range(start, end, freq="MS")
    for sid, base in {"CPIAUCSL": 100.0, "UNRATE": 5.0, "INDPRO": 80.0}.items():
        level = base * np.exp(np.cumsum(rng.normal(0.002, 0.005, len(months)))) if sid != "UNRATE" \
            else np.clip(base + np.cumsum(rng.normal(0, 0.1, len(months))), 3, 12)
        rows, latest = [], []
        for m, x in zip(months, level):
            first = m + pd.offsets.MonthEnd(0) + pd.Timedelta(days=15)
            rev = first + pd.DateOffset(months=1)
            if first > pd.Timestamp(end):
                continue
            rows.append((m, round(x * 0.99, 3), first, rev - pd.Timedelta(days=1)))
            rows.append((m, round(x, 3), rev, pd.Timestamp("2262-04-11")))
            latest.append((m, round(x, 3)))
        v = pd.DataFrame(rows, columns=["date", "value", "realtime_start", "realtime_end"])
        v["realtime_end"] = v["realtime_end"].dt.strftime("%Y-%m-%d").replace("2262-04-11", "9999-12-31")
        v.to_csv(raw_dir / f"{sid}_vintages.csv", index=False)
        pd.DataFrame(latest, columns=["date", "value"]).to_csv(raw_dir / f"{sid}_latest.csv", index=False)
    # ETF prices from Nov 2004; SPY does badly in stress
    pdays = days[days >= "2004-11-18"]
    s = stress[-len(pdays):]
    rets = {
        "SPY": rng.normal(0.0005, 0.01, len(pdays)) - 0.0015 * s,
        "IEF": rng.normal(0.0002, 0.004, len(pdays)) + 0.0003 * s,
        "GLD": rng.normal(0.0003, 0.01, len(pdays)),
    }
    px = pd.DataFrame({k: 100 * np.cumprod(1 + v) for k, v in rets.items()}, index=pdays)
    px.index.name = "date"
    px.to_csv(raw_dir / "prices.csv")
