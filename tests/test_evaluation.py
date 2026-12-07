import numpy as np
import pandas as pd
import pytest

from macroregime import evaluation as E


def test_style_analysis_recovers_known_mix():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(0, 0.03, (120, 3)), columns=["SPY", "IEF", "GLD"])
    X["CASH"] = 0.001
    y = X.values @ np.array([0.5, 0.3, 0.2, 0.0]) + rng.normal(0, 0.0005, 120)
    w = E.style_weights(y, X.values)
    assert w == pytest.approx([0.5, 0.3, 0.2, 0.0], abs=0.02)
    assert w.sum() == pytest.approx(1) and (w >= -1e-9).all()


def test_bootstrap_identical_series_has_zero_difference():
    idx = pd.date_range("2000-01-31", periods=60, freq="ME")
    x = pd.Series(np.random.default_rng(1).normal(0.005, 0.03, 60), index=idx)
    r = E.bootstrap_sharpe_diff(x, x, n=200)
    assert r["diff"] == pytest.approx(0) and r["ci_low"] == pytest.approx(0)


def test_bootstrap_detects_clearly_better_series():
    idx = pd.date_range("2000-01-31", periods=240, freq="ME")
    rng = np.random.default_rng(2)
    noise = rng.normal(0, 0.03, 240)
    a = pd.Series(0.02 + noise, index=idx)
    b = pd.Series(0.00 + noise + rng.normal(0, 0.01, 240), index=idx)
    assert E.bootstrap_sharpe_diff(a, b, n=1000)["p_one_sided"] < 0.01


def test_deflated_sharpe_falls_with_more_trials():
    x = pd.Series(np.random.default_rng(3).normal(0.006, 0.03, 144))
    one = E.deflated_sharpe(x, 1, 0.01)["DSR"]
    many = E.deflated_sharpe(x, 50, 0.01)["DSR"]
    assert many < one
    # with a single trial the benchmark Sharpe is 0, so DSR equals the probabilistic Sharpe vs 0
    assert one == pytest.approx(E.deflated_sharpe(x, 1, 0.01)["PSR_vs_0"])


def test_yearly_returns_compound():
    idx = pd.date_range("2020-01-31", periods=24, freq="ME")
    m = pd.DataFrame({"x": 0.01}, index=idx)
    assert E.yearly_returns(m)["x"].tolist() == pytest.approx([1.01 ** 12 - 1] * 2)


def test_cvar_hand_example():
    x = np.array([0.02, -0.10, 0.01, -0.04] + [0.01] * 16)   # 20 months, worst 5% = 1 month
    assert E.cvar(x, 0.05) == pytest.approx(-0.10)
    assert E.cvar(x, 0.10) == pytest.approx(-0.07)             # worst 2 months


def test_cvar_bootstrap_sign():
    idx = pd.date_range("2000-01-31", periods=240, freq="ME")
    rng = np.random.default_rng(5)
    b = pd.Series(rng.normal(0.005, 0.04, 240), index=idx)
    a = b.clip(lower=-0.03)                                    # same series with losses capped
    r = E.bootstrap_cvar_diff(a, b, n=500)
    assert r["diff"] > 0 and r["p_one_sided"] < 0.05
