"""Signals -> target weights -> daily portfolio with drift, execution lag and trading costs."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config
from .features import expanding_zscore
from .regimes import fit_regimes
from .weights import cap_weights, regime_weights

RISKY = ["SPY", "IEF", "GLD"]


# ------------------------------------------------------------------ returns
def daily_returns(prices: pd.DataFrame, tbill: pd.Series) -> pd.DataFrame:
    """Daily total returns of the ETFs (adjusted closes) plus cash accrual from the T-bill rate
    known at the previous close (actual/360 money-market convention)."""
    px = prices[RISKY].dropna()
    r = px.pct_change().iloc[1:]
    # FRED marks holidays as missing values: drop them first, then carry the last known rate
    rate = tbill.dropna().reindex(px.index, method="ffill").shift(1).iloc[1:] / 100
    days = px.index.to_series().diff().dt.days.iloc[1:]
    r["CASH"] = rate * days / 360
    if r.isna().any().any():
        raise ValueError(f"missing daily returns:\n{r[r.isna().any(axis=1)].head()}")
    return r


def monthly_returns(daily: pd.DataFrame) -> pd.DataFrame:
    m = (1 + daily).resample("ME").prod() - 1
    return m


# ------------------------------------------------------------------ signals
def make_signals(cfg: Config, panel: pd.DataFrame, monthly: pd.DataFrame) -> pd.DataFrame:
    """One row per decision month-end: target weights (SPY, IEF, GLD, CASH), regime, stress weights.
    Everything in row d is computed from panel rows <= d and returns realised <= d."""
    cols = list(cfg.features)
    X_all = panel.loc[cfg.feature_start:, cols].dropna()
    excess = monthly[RISKY].sub(monthly["CASH"], axis=0)
    dates = pd.date_range(cfg.backtest_start, cfg.oos_end, freq="ME")
    spy_index = (1 + monthly["SPY"].dropna()).cumprod()   # total-return price, month-end
    out = []
    for d in dates:
        row = {"date": d, "regime": np.nan, "n_regime": 0}
        X = X_all.loc[:d]
        if cfg.model == "static" or len(X) < cfg.min_train_months or X.index[-1] != d:
            w = cap_weights(pd.Series(cfg.static_weights, dtype=float), cfg.max_weight)
            stress_w = w
        else:
            Xz, _, _ = expanding_zscore(X, d)
            labels = fit_regimes(Xz.values, cols, cfg.model, cfg.k, cfg.random_state, cfg.hmm_restarts,
                                 cfg.hmm_persistence)
            labels = pd.Series(labels, index=Xz.index)
            cur = int(labels.iloc[-1])
            w, n = regime_weights(excess, labels, cur, d, cfg.static_weights, cfg.max_weight, cfg.shrink_n0)
            stress_w, _ = regime_weights(excess, labels, cfg.k - 1, d, cfg.static_weights,
                                         cfg.max_weight, cfg.shrink_n0)
            row |= {"regime": cur, "n_regime": n}
        row |= {a: w.get(a, 0.0) for a in RISKY}
        if cfg.trend_filter:
            px = spy_index.loc[:d]
            below = len(px) >= cfg.trend_months and px.iloc[-1] < px.iloc[-cfg.trend_months:].mean()
            row["trend_off"] = bool(below)
            if below:
                row["SPY"] = 0.0
        row["CASH"] = 1 - sum(row[a] for a in RISKY)
        row |= {f"stress_{a}": stress_w.get(a, 0.0) for a in RISKY}
        out.append(row)
    return pd.DataFrame(out).set_index("date")


def fixed_signals(weights: dict, start: str, end: str) -> pd.DataFrame:
    dates = pd.date_range(start, end, freq="ME")
    df = pd.DataFrame({a: weights.get(a, 0.0) for a in RISKY}, index=dates)
    df["CASH"] = 1 - df[RISKY].sum(axis=1)
    return df


# ------------------------------------------------------------------ simulation
def _execution_day(days: pd.DatetimeIndex, signal_date: pd.Timestamp, lag: int):
    """Last trading day <= signal_date is when the signal is known; trade `lag` trading days later."""
    i = days.searchsorted(signal_date, side="right") - 1 + lag
    return days[i] if 0 <= i < len(days) else None


def emergency_triggers(cfg: Config, market: pd.DataFrame, days: pd.DatetimeIndex) -> list:
    """Weekly check (last trading day of each week): VIX above level, or Baa-10y spread up by more
    than `emergency_credit_jump` points versus the previous weekly check."""
    m = market[["vix", "credit"]].reindex(days, method="ffill")
    weekly = m.groupby(days.to_period("W-FRI")).tail(1)
    jump = weekly["credit"].diff()
    hit = (weekly["vix"] > cfg.emergency_vix) | (jump > cfg.emergency_credit_jump)
    return list(weekly.index[hit])


def simulate(signals: pd.DataFrame, daily: pd.DataFrame, cost: float, lag: int = 1,
             start: str | None = None, end: str | None = None,
             emergency_dates: list | None = None, rebalance: bool = True,
             emergency_rule: str = "halve_spy") -> dict:
    """Daily simulation. Weights drift with prices between trades. Cost = cost * sum |dw| over
    risky assets (cash leg is free). rebalance=False means trade only once (buy-and-hold).

    Emergency rules (version d), applied on the trading day after a weekly trigger:
      halve_spy       sell half of the CURRENT SPY holding into T-bills; at most once per calendar
                      month; held until the next month-end rebalance (pre-registered Dec 7 2026)
      stress_weights  move to the stress-regime weights of the latest signal (original rule)"""
    if daily[RISKY + ["CASH"]].isna().any().any():
        raise ValueError("daily returns contain NaN; pandas would silently drop them from the NAV")
    days = daily.index
    targets = {}
    for d, row in signals.iterrows():
        ex = _execution_day(days, d, lag)
        if ex is not None:
            targets[ex] = row[RISKY + ["CASH"]].astype(float)
    halve_days = set()
    if emergency_dates and emergency_rule == "halve_spy":
        for e in emergency_dates:
            ex = _execution_day(days, e, lag)
            if ex is not None and ex not in targets:
                halve_days.add(ex)
    elif emergency_dates and emergency_rule == "stress_weights":
        stress_cols = [f"stress_{a}" for a in RISKY]
        for e in emergency_dates:
            ex = _execution_day(days, e, lag)
            if ex is None or ex in targets:
                continue
            # stress weights from the most recent month-end signal known at e
            prev = signals.loc[:e]
            if prev.empty:
                continue
            sw = prev.iloc[-1][stress_cols].astype(float).values
            # only move if the stress mix is more defensive (less SPY) than this month's target
            if sw[0] >= float(prev.iloc[-1]["SPY"]):
                continue
            targets[ex] = pd.Series(list(sw) + [1 - sw.sum()], index=RISKY + ["CASH"])
    first = min(targets) if targets else None
    sim_days = days[(days >= first)]
    if start:
        sim_days = sim_days[sim_days >= pd.Timestamp(start)]
    if end:
        sim_days = sim_days[sim_days <= pd.Timestamp(end)]

    w = pd.Series(0.0, index=RISKY + ["CASH"])
    w["CASH"] = 1.0
    nav, navs, costs, wlog, turns = 1.0, [], [], [], []
    started, halved_month = False, None
    emergencies = []
    for t in sim_days:
        r = daily.loc[t, RISKY + ["CASH"]]
        if started:
            gross = float((w * (1 + r)).sum())
            w = w * (1 + r) / gross
            nav *= gross
        c = 0.0
        if t in targets and (rebalance or not started):
            tgt = targets[t]
            turn = float((tgt[RISKY] - w[RISKY]).abs().sum())
            c = cost * turn
            nav *= 1 - c
            w = tgt.copy()
            turns.append((t, turn))
            started = True
        elif started and t in halve_days and halved_month != (t.year, t.month):
            sold = float(w["SPY"]) / 2
            c = cost * sold
            nav *= 1 - c
            w["SPY"] -= sold
            w["CASH"] += sold
            turns.append((t, sold))
            emergencies.append(t)
            halved_month = (t.year, t.month)
        if started:
            navs.append((t, nav))
            costs.append((t, c))
            wlog.append(w.rename(t))
    nav_s = pd.Series(dict(navs))
    turn_s = pd.Series(dict(turns)) if turns else pd.Series(dtype=float)
    return {"nav": nav_s, "costs": pd.Series(dict(costs)), "weights": pd.DataFrame(wlog),
            "turnover": turn_s, "emergencies": emergencies}


def monthly_from_nav(nav: pd.Series) -> pd.Series:
    """Month-end to month-end returns; the starting NAV of 1.0 is placed at the previous month-end."""
    m = nav.resample("ME").last()
    start = pd.Series([1.0], index=[m.index[0] - pd.offsets.MonthEnd(1)])
    return pd.concat([start, m]).pct_change().dropna()
