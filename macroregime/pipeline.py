"""End-to-end helpers used by the scripts and the tests."""
from __future__ import annotations

import pandas as pd

from .backtest import (daily_returns, emergency_triggers, fixed_signals, make_signals,
                       monthly_from_nav, monthly_returns, simulate)
from .config import RAW_DIR, Config
from .data import load_market, load_prices, load_vintages
from .features import build_panel
from .metrics import summary


def load_all(raw_dir=RAW_DIR, cfg: Config = Config()):
    market = load_market(raw_dir)
    vint = load_vintages(raw_dir)
    prices = load_prices(raw_dir)
    panel = build_panel(market, vint, cfg.feature_start, cfg.oos_end)
    daily = daily_returns(prices, market["tbill"])
    monthly = monthly_returns(daily)
    return {"market": market, "panel": panel, "daily": daily, "monthly": monthly}


def run_variant(cfg: Config, data: dict, end: str, cost: float | None = None,
                signals: pd.DataFrame | None = None) -> dict:
    """Build signals up to `end` and simulate. Nothing after `end` is touched.
    Pass `signals` from an earlier run to re-simulate with a different cost without re-fitting."""
    cfg_end = cfg.with_(oos_end=end)
    cost = cfg.total_cost if cost is None else cost
    if signals is None:
        signals = make_signals(cfg_end, data["panel"].loc[:end], data["monthly"].loc[:end])
    emerg = emergency_triggers(cfg, data["market"].loc[:end], data["daily"].loc[:end].index) \
        if cfg.emergency else None
    sim = simulate(signals, data["daily"].loc[:end], cost, cfg.execution_lag_days, end=end,
                   emergency_dates=emerg, emergency_rule=cfg.emergency_rule)
    sim["signals"] = signals
    sim["monthly"] = monthly_from_nav(sim["nav"])
    return sim


def run_benchmark(weights: dict, data: dict, start: str, end: str, cost: float,
                  rebalance: bool = True, lag: int = 1) -> dict:
    sig = fixed_signals(weights, start, end)
    sim = simulate(sig, data["daily"].loc[:end], cost, lag, end=end, rebalance=rebalance)
    sim["monthly"] = monthly_from_nav(sim["nav"])
    return sim


def evaluate(sim: dict, data: dict, start: str, end: str) -> dict:
    r = sim["monthly"].loc[start:end]
    rf = data["monthly"]["CASH"]
    t = sim["turnover"]
    years = len(r) / 12
    turn = t.loc[start:end].sum() / years if len(t) and years > 0 else 0.0
    return summary(r, rf, turn)
