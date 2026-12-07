"""Metric formulas vs. numbers computed by hand (same example is in tests/hand_examples.xlsx).
r = +10%, -5%, +2% ; rf = 0
  growth = 1.10 * 0.95 * 1.02 = 1.0659 ; CAGR = 1.0659^(12/3) - 1 = 0.290820
  mean = 0.023333 ; sample std = 0.0750555 ; Sharpe = 0.023333/0.0750555*sqrt(12) = 1.076923
  wealth 1.10, 1.045, 1.0659 ; peak 1.10 ; MaxDD = 1.045/1.10 - 1 = -0.05
  downside dev = sqrt(0.05^2/3) = 0.0288675 ; Sortino = 0.023333/0.0288675*sqrt(12) = 2.800000
"""
import numpy as np
import pandas as pd
import pytest

from macroregime import metrics as M

IDX = pd.date_range("2020-01-31", periods=3, freq="ME")
R = pd.Series([0.10, -0.05, 0.02], index=IDX)
RF0 = pd.Series(0.0, index=IDX)


def test_cagr():
    assert M.cagr(R) == pytest.approx(0.290820, abs=1e-6)


def test_sharpe_annualisation_uses_sqrt12():
    assert M.sharpe(R, RF0) == pytest.approx(1.076923, abs=1e-6)


def test_sharpe_subtracts_risk_free():
    rf = pd.Series(0.01, index=IDX)
    ex = R - 0.01
    assert M.sharpe(R, rf) == pytest.approx(ex.mean() / ex.std(ddof=1) * np.sqrt(12))


def test_sortino():
    assert M.sortino(R, RF0) == pytest.approx(2.8, abs=1e-6)


def test_max_drawdown():
    assert M.max_drawdown(R) == pytest.approx(-0.05)


def test_drawdown_counts_initial_capital():
    r = pd.Series([-0.10, 0.05], index=IDX[:2])
    assert M.max_drawdown(r) == pytest.approx(-0.10)


def test_calmar():
    assert M.calmar(R) == pytest.approx(0.290820 / 0.05, rel=1e-5)


def test_compounding_not_summing():
    r = pd.Series([0.5, -0.5], index=IDX[:2])
    assert (1 + r).prod() - 1 == pytest.approx(-0.25)
    assert M.cagr(r) < 0
