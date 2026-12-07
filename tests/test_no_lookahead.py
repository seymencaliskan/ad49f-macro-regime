"""The most important test: changing ANY data after date D must not change a single decision
made on or before D. If a feature, standardisation, regime fit or weight used future data, this
would fail."""
import numpy as np
import pandas as pd
import pytest

from macroregime.config import Config
from macroregime.features import vintage_as_of
from macroregime.pipeline import load_all, run_variant

D = "2008-06-30"


def _corrupt(data, D):
    D = pd.Timestamp(D)
    out = {k: v.copy() for k, v in data.items()}
    rng = np.random.default_rng(99)
    for k in ["market", "daily", "monthly"]:
        m = out[k].index > D
        out[k].loc[m] = out[k].loc[m] * (1 + rng.normal(0, 0.5, out[k].loc[m].shape))
    m = out["panel"].index > D
    num = out["panel"].select_dtypes("number").columns
    out["panel"].loc[m, num] = out["panel"].loc[m, num] * 3 + 7
    return out


@pytest.mark.parametrize("model,persist,emerg,trend", [("kmeans", 0.0, False, False),
                                                       ("hmm", 0.0, False, False),
                                                       ("hmm", 0.7, False, False),
                                                       ("kmeans", 0.0, True, True)])
def test_decisions_unchanged_by_future_data(synth_dir, model, persist, emerg, trend):
    cfg = Config(model=model, k=3, hmm_restarts=1, feature_start="1990-01-31",
                 hmm_persistence=persist, emergency=emerg, emergency_vix=25.0, trend_filter=trend)
    data = load_all(synth_dir, cfg)
    end = "2009-06-30"
    ra, rb = run_variant(cfg, data, end), run_variant(cfg, _corrupt(data, D), end)
    pd.testing.assert_frame_equal(ra["signals"].loc[:D], rb["signals"].loc[:D])
    # the simulated portfolio up to D (incl. emergency trades) must not change either
    pd.testing.assert_series_equal(ra["nav"].loc[:D], rb["nav"].loc[:D])


def test_vintage_respects_publication_date(synth_dir):
    from macroregime.data import load_vintages
    v, _ = load_vintages(synth_dir)["CPIAUCSL"]
    d = pd.Timestamp("2010-01-31")
    s = vintage_as_of(v, d)
    assert s.index.max() == pd.Timestamp("2009-12-01")   # Dec obs published Jan 15 -> known
    d2 = pd.Timestamp("2010-01-10")
    assert vintage_as_of(v, d2).index.max() == pd.Timestamp("2009-11-01")  # not yet published
    rows = v[v["date"] == pd.Timestamp("2009-12-01")]
    assert s.loc["2009-12-01"] == rows.sort_values("realtime_start").iloc[0]["value"]  # first release


def test_panel_never_uses_unpublished_macro(synth_dir):
    cfg = Config()
    data = load_all(synth_dir, cfg)
    p = data["panel"]
    for c in ["cpi_yoy_obs", "unrate_3m_obs", "indpro_yoy_obs"]:
        assert (p[c] < p.index.to_period("M").to_timestamp()).all()
