"""Performance metrics on MONTHLY returns. Each formula is checked against hand-computed
examples in tests/test_metrics.py (and tests/hand_examples.xlsx)."""
from __future__ import annotations

import numpy as np
import pandas as pd

PERIODS = 12


def cagr(r: pd.Series) -> float:
    growth = (1 + r).prod()
    years = len(r) / PERIODS
    return growth ** (1 / years) - 1


def ann_vol(r: pd.Series) -> float:
    return r.std(ddof=1) * np.sqrt(PERIODS)


def sharpe(r: pd.Series, rf: pd.Series) -> float:
    """Annualised Sharpe: mean monthly excess return / std of monthly excess return * sqrt(12)."""
    ex = (r - rf.reindex(r.index).fillna(0)).dropna()
    return ex.mean() / ex.std(ddof=1) * np.sqrt(PERIODS)


def sortino(r: pd.Series, rf: pd.Series) -> float:
    """Downside deviation = sqrt(mean(min(excess,0)^2)) over ALL months (target = risk-free)."""
    ex = (r - rf.reindex(r.index).fillna(0)).dropna()
    dd = np.sqrt((np.minimum(ex, 0) ** 2).mean())
    return ex.mean() / dd * np.sqrt(PERIODS) if dd > 0 else np.nan


def drawdown(r: pd.Series) -> pd.Series:
    wealth = (1 + r).cumprod()
    peak = np.maximum.accumulate(np.r_[1.0, wealth.values])[1:]  # starting wealth 1 counts as a peak
    return pd.Series(wealth.values / peak - 1, index=r.index)


def max_drawdown(r: pd.Series) -> float:
    return drawdown(r).min()


def calmar(r: pd.Series) -> float:
    mdd = max_drawdown(r)
    return cagr(r) / abs(mdd) if mdd < 0 else np.nan


def summary(r: pd.Series, rf: pd.Series, turnover_annual: float | None = None) -> dict:
    out = {
        "CAGR": cagr(r), "Vol": ann_vol(r), "Sharpe": sharpe(r, rf), "Sortino": sortino(r, rf),
        "MaxDD": max_drawdown(r), "Calmar": calmar(r), "Months": len(r),
    }
    if turnover_annual is not None:
        out["Turnover/yr"] = turnover_annual
    return out
