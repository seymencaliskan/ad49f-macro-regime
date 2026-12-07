import numpy as np
import pandas as pd
import pytest

from macroregime.backtest import RISKY, fixed_signals, monthly_from_nav, simulate
from macroregime.weights import regime_weights


def _daily(n=60, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n)
    d = pd.DataFrame(rng.normal(0, 0.01, (n, 3)), index=idx, columns=RISKY)
    d["CASH"] = 0.0001
    return d


def test_buy_and_hold_matches_price_path():
    d = _daily()
    sig = fixed_signals({"SPY": 1.0}, "2020-01-31", "2020-03-31")
    sim = simulate(sig, d, cost=0.0, lag=1, rebalance=False)
    first = sim["nav"].index[0]
    expected = (1 + d.loc[d.index > first, "SPY"]).prod()
    assert sim["nav"].iloc[-1] == pytest.approx(expected)


def test_cost_charged_on_traded_amount():
    d = _daily()
    sig = fixed_signals({"SPY": 1.0}, "2020-01-31", "2020-01-31")
    sim = simulate(sig, d, cost=0.0007, lag=1)
    assert sim["nav"].iloc[0] == pytest.approx(1 - 0.0007)   # bought 100% SPY from cash


def test_execution_lag_one_day():
    d = _daily()
    sig = fixed_signals({"SPY": 1.0}, "2020-01-31", "2020-01-31")
    sim = simulate(sig, d, cost=0.0, lag=1)
    assert sim["nav"].index[0] == pd.Timestamp("2020-02-03")  # first trading day after Jan 31


def test_weights_drift_between_rebalances():
    d = _daily()
    sig = fixed_signals({"SPY": 0.5, "IEF": 0.5}, "2020-01-31", "2020-01-31")
    sim = simulate(sig, d, cost=0.0, lag=1)
    w = sim["weights"].iloc[-1]
    assert w.sum() == pytest.approx(1.0)
    assert w["SPY"] != pytest.approx(0.5)


def test_monthly_from_nav_includes_first_month():
    idx = pd.to_datetime(["2020-01-02", "2020-01-31", "2020-02-28"])
    m = monthly_from_nav(pd.Series([1.0, 1.1, 1.21], index=idx))
    assert list(m.round(6)) == [0.1, 0.1]


def test_regime_weights_cap_and_cash():
    idx = pd.date_range("2010-01-31", periods=40, freq="ME")
    ex = pd.DataFrame({"SPY": 0.02, "IEF": -0.01, "GLD": -0.01}, index=idx)
    ex["SPY"] += np.random.default_rng(0).normal(0, 0.01, 40)
    ex["IEF"] += np.random.default_rng(1).normal(0, 0.01, 40)
    ex["GLD"] += np.random.default_rng(2).normal(0, 0.01, 40)
    labels = pd.Series(0, index=idx)
    w, n = regime_weights(ex, labels, 0, idx[-1], {"SPY": 1/3, "IEF": 1/3, "GLD": 1/3}, 0.6, 0)
    assert n == 39                       # last month's next return is not yet known
    assert w["SPY"] == pytest.approx(0.6)  # capped
    assert w.sum() <= 1 + 1e-12 and (w >= 0).all()


def test_regime_weights_ignore_unrealised_returns():
    idx = pd.date_range("2010-01-31", periods=10, freq="ME")
    ex = pd.DataFrame(0.0, index=idx, columns=RISKY)
    labels = pd.Series(0, index=idx)
    _, n = regime_weights(ex, labels, 0, idx[4], {"SPY": 1/3, "IEF": 1/3, "GLD": 1/3}, 0.6, 0)
    assert n <= 4


def test_tbill_holidays_do_not_create_missing_cash_returns():
    from macroregime.backtest import daily_returns
    idx = pd.bdate_range("2020-01-01", periods=10)
    px = pd.DataFrame(100.0, index=idx, columns=RISKY)
    tb = pd.Series(2.0, index=idx)
    tb.iloc[4] = np.nan                      # FRED holiday row ('.')
    r = daily_returns(px, tb)
    assert not r.isna().any().any()
    assert r["CASH"].iloc[4] == pytest.approx(0.02 / 360 * 1)


def test_simulate_refuses_nan_returns():
    d = _daily()
    d.iloc[5, 0] = np.nan
    sig = fixed_signals({"SPY": 1.0}, "2020-01-31", "2020-01-31")
    with pytest.raises(ValueError):
        simulate(sig, d, cost=0.0, lag=1)


def test_persistent_path_needs_confidence_to_switch():
    from macroregime.regimes import persistent_path
    p = np.array([[0.9, 0.1], [0.4, 0.6], [0.25, 0.75], [0.6, 0.4], [0.2, 0.8]])
    assert list(persistent_path(p, 0.7)) == [0, 0, 1, 1, 1]
    assert list(p.argmax(axis=1)) == [0, 1, 1, 0, 1]


def test_emergency_halves_current_spy_once_per_month():
    d = _daily(n=80)
    sig = fixed_signals({"SPY": 0.6, "IEF": 0.4}, "2020-01-31", "2020-02-29")
    days = d.index
    triggers = [pd.Timestamp("2020-02-07"), pd.Timestamp("2020-02-14")]  # two triggers in Feb
    sim = simulate(sig, d, cost=0.001, lag=1, emergency_dates=triggers, emergency_rule="halve_spy")
    assert sim["emergencies"] == [pd.Timestamp("2020-02-10")]            # only the first one acts
    w = sim["weights"]
    before = w.loc["2020-02-07", "SPY"] * (1 + d.loc["2020-02-10", "SPY"]) / (
        (w.loc["2020-02-07"] * (1 + d.loc["2020-02-10"])).sum())
    assert w.loc["2020-02-10", "SPY"] == pytest.approx(before / 2)
    assert w.loc["2020-02-10"].sum() == pytest.approx(1.0)
    assert sim["turnover"].loc["2020-02-10"] == pytest.approx(before / 2)
    # back to target at the next month-end rebalance
    assert w.loc["2020-03-02", "SPY"] == pytest.approx(0.6)


def test_trend_filter_moves_spy_to_cash_below_10m_average():
    from macroregime.backtest import make_signals
    from macroregime.config import Config
    idx = pd.date_range("2004-12-31", periods=24, freq="ME")
    spy = [0.01] * 12 + [-0.05] * 4 + [0.03] * 8     # rally, sell-off, recovery
    monthly = pd.DataFrame({"SPY": spy, "IEF": 0.0, "GLD": 0.0, "CASH": 0.0}, index=idx)
    panel = pd.DataFrame(index=idx)
    cfg = Config(model="static", trend_filter=True, backtest_start="2004-12-31", oos_end=str(idx[-1].date()))
    sig = make_signals(cfg, panel.reindex(columns=list(cfg.features)), monthly)
    px = (1 + monthly["SPY"]).cumprod()
    expect = (px < px.rolling(10).mean())
    assert (sig["trend_off"] == expect).all()
    assert (sig.loc[sig["trend_off"], "SPY"] == 0).all()
    assert np.allclose(sig[["SPY", "IEF", "GLD", "CASH"]].sum(axis=1), 1)
    assert not sig["trend_off"].iloc[:9].any()       # inactive until 10 prices exist
