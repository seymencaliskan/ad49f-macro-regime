"""Turn a regime into portfolio weights, using only past (regime, next-month return) pairs.

Rule (stated in advance, not tuned):
  1. For the current regime, take every past month that the current model put in the same regime
     and whose FOLLOWING month's return is already known on the decision date.
  2. For each asset, Sharpe = mean / std of its monthly return in excess of the T-bill.
  3. Negative Sharpe -> 0. Normalise the positive ones to sum to 1.
  4. Shrink towards the static mix: w = n/(n+n0) * w_regime + n0/(n+n0) * w_static,
     where n is the number of past months in that regime (few months -> mostly static).
  5. Cap each asset at max_weight; whatever is left goes to cash (T-bill).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def cap_weights(w: pd.Series, cap: float) -> pd.Series:
    """Clip at `cap`; the clipped excess goes to cash (never re-levered into other assets)."""
    return w.clip(lower=0.0, upper=cap)


def regime_weights(excess: pd.DataFrame, labels: pd.Series, current: int, d: pd.Timestamp,
                   static: dict, cap: float, n0: int) -> tuple[pd.Series, int]:
    """excess: monthly excess returns indexed by month-end (return earned DURING that month).
    labels: regime of each past decision month-end (from the model fitted at d)."""
    assets = list(static)
    w_static = pd.Series(static, dtype=float)[assets]
    # pair regime at month-end t with the return of the next month (t, t+1]
    nxt = excess[assets].shift(-1)
    nxt.index.name = "date"
    pairs = pd.concat([labels.rename("regime"), nxt], axis=1, join="inner")
    # the next-month return must already be realised on decision date d
    realised_end = pairs.index + pd.offsets.MonthEnd(1)
    pairs = pairs[(realised_end <= d)].dropna()
    sub = pairs[pairs["regime"] == current][assets]
    n = len(sub)
    if n >= 3:
        sd = sub.std(ddof=1).replace(0, np.nan)
        sharpe = (sub.mean() / sd).fillna(0.0)
        pos = sharpe.clip(lower=0)
        w_reg = pos / pos.sum() if pos.sum() > 0 else pos * 0.0  # all negative -> all cash
    else:
        w_reg, n = w_static.copy(), 0
    lam = n / (n + n0)
    w = lam * w_reg + (1 - lam) * w_static
    return cap_weights(w, cap), n
