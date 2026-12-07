"""Evaluation added in pre-registration addendum 2 (fixed before the out-of-sample run)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import kurtosis, norm, skew

EULER = 0.5772156649


# ------------------------------------------------------------- significance
def _sharpe_m(x: np.ndarray) -> float:
    return x.mean() / x.std(ddof=1)


def cvar(x: np.ndarray, level: float = 0.05) -> float:
    """Average of the worst `level` share of returns (at least one observation)."""
    k = max(1, int(np.floor(level * len(x))))
    return float(np.sort(x)[:k].mean())


def _paired_block_bootstrap(a: pd.Series, b: pd.Series, stat, n: int, block: int, seed: int) -> dict:
    j = pd.concat([a, b], axis=1, join="inner").dropna().values
    T = len(j)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(T / block))
    diffs = np.empty(n)
    for i in range(n):
        starts = rng.integers(0, T, nb)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:T] % T
        s = j[idx]
        diffs[i] = stat(s[:, 0]) - stat(s[:, 1])
    point = stat(j[:, 0]) - stat(j[:, 1])
    return {"diff": point, "ci_low": np.percentile(diffs, 2.5), "ci_high": np.percentile(diffs, 97.5),
            "p_one_sided": float((diffs <= 0).mean()), "months": T}


def bootstrap_sharpe_diff(ex_a: pd.Series, ex_b: pd.Series, n: int = 5000, block: int = 6,
                          seed: int = 42) -> dict:
    """Paired circular block bootstrap of the annualised Sharpe difference a - b.
    ex_a, ex_b: monthly EXCESS returns over the same months."""
    return _paired_block_bootstrap(ex_a, ex_b, lambda x: _sharpe_m(x) * np.sqrt(12), n, block, seed)


def bootstrap_cvar_diff(r_a: pd.Series, r_b: pd.Series, level: float = 0.05, n: int = 5000,
                        block: int = 6, seed: int = 42) -> dict:
    """CVaR(a) - CVaR(b) on monthly total returns; positive = a loses less in its worst months."""
    return _paired_block_bootstrap(r_a, r_b, lambda x: cvar(x, level), n, block, seed)


def expected_max_sharpe(n_trials: int, var_trials: float) -> float:
    """Expected maximum Sharpe among n_trials skill-less strategies (Bailey & Lopez de Prado 2014)."""
    if n_trials < 2:
        return 0.0
    return np.sqrt(var_trials) * ((1 - EULER) * norm.ppf(1 - 1 / n_trials)
                                  + EULER * norm.ppf(1 - 1 / (n_trials * np.e)))


def deflated_sharpe(ex: pd.Series, n_trials: int, var_trials: float) -> dict:
    """Probability that the true (monthly) Sharpe exceeds the best Sharpe expected from luck alone,
    given n_trials tries whose (monthly, non-annualised) Sharpe ratios have variance var_trials."""
    x = ex.dropna().values
    T = len(x)
    sr = _sharpe_m(x)
    sr0 = expected_max_sharpe(n_trials, var_trials)
    g3, g4 = skew(x), kurtosis(x, fisher=False)
    denom = np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    dsr = norm.cdf((sr - sr0) * np.sqrt(T - 1) / denom)
    psr0 = norm.cdf(sr * np.sqrt(T - 1) / denom)   # probabilistic Sharpe vs 0, no deflation
    return {"sharpe_ann": sr * np.sqrt(12), "sr0_ann": sr0 * np.sqrt(12), "DSR": dsr, "PSR_vs_0": psr0,
            "n_trials": n_trials, "months": T}


def trials_from_log(log: pd.DataFrame, period: str = "dev") -> tuple[int, float]:
    """Distinct configurations tried on the development sample and the variance of their monthly Sharpe."""
    d = log[(log["period"] == period) & ~log["name"].str.startswith("bench")]
    d = d.drop_duplicates(subset=["config"], keep="last")
    return len(d), float((d["Sharpe"] / np.sqrt(12)).var(ddof=1))


# ------------------------------------------------------------- descriptive
def yearly_returns(monthly: pd.DataFrame) -> pd.DataFrame:
    return (1 + monthly).groupby(monthly.index.year).prod() - 1


def regime_profile(panel: pd.DataFrame, regimes: pd.Series, cols: list[str]) -> pd.DataFrame:
    j = pd.concat([panel[cols], regimes.rename("regime")], axis=1, join="inner").dropna()
    out = j.groupby("regime")[cols].mean()
    out["months"] = j.groupby("regime").size()
    return out


# ------------------------------------------------------------- style analysis
def style_weights(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Sharpe (1992) style analysis: min ||y - Xw||^2 s.t. w >= 0, sum w = 1."""
    k = X.shape[1]
    res = minimize(lambda w: ((y - X @ w) ** 2).sum(), np.full(k, 1 / k), method="SLSQP",
                   bounds=[(0, 1)] * k, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
    return res.x


def rolling_style(fund: pd.Series, factors: pd.DataFrame, window: int = 36) -> pd.DataFrame:
    j = pd.concat([fund.rename("y"), factors], axis=1, join="inner").dropna()
    rows = {}
    for i in range(window, len(j) + 1):
        w = j.iloc[i - window:i]
        b = style_weights(w["y"].values, w[factors.columns].values)
        pred = w[factors.columns].values @ b
        r2 = 1 - ((w["y"].values - pred) ** 2).sum() / ((w["y"] - w["y"].mean()) ** 2).sum()
        rows[j.index[i - 1]] = dict(zip(factors.columns, b)) | {"R2": r2}
    return pd.DataFrame(rows).T
