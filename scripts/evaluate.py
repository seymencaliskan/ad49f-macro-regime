"""Pre-registered evaluation (docs/pre_registration.md, addendum 2).
    python scripts/evaluate.py --period dev     # 2005-2016, any time
    (run_oos.py calls it with --period oos after the one-time run)"""
from pathlib import Path

import pandas as pd
from common import args

from macroregime.config import PEERS, RAW_DIR, Config
from macroregime.data import load_peers
from macroregime.evaluation import (bootstrap_cvar_diff, bootstrap_sharpe_diff, cvar, deflated_sharpe, regime_profile,
                                    rolling_style, trials_from_log, yearly_returns)
from macroregime.metrics import summary
from macroregime.pipeline import load_all

PERIODS = {"dev": ("2005-01-01", "2016-12-31"), "oos": ("2017-01-01", "2025-12-31")}
STRATS = ["a_static", "b_kmeans", "c_hmm", "d_emergency", "e_trend"]
FEATURES = ["curve", "vix", "credit", "cpi_yoy", "unrate_3m", "indpro_yoy"]


def run(period: str, raw=RAW_DIR, out_root=Path("results")):
    out_root = Path(out_root)
    src = out_root / period
    dst = src / "evaluation"
    dst.mkdir(parents=True, exist_ok=True)
    start, end = PERIODS[period]
    data = load_all(Path(raw), Config())
    rf = data["monthly"]["CASH"]
    mr = pd.read_csv(src / "monthly_returns.csv", index_col=0, parse_dates=True).loc[start:end]
    strats = [s for s in STRATS if s in mr.columns]
    ex = mr.sub(rf.reindex(mr.index), axis=0)

    # 1. significance of Sharpe differences
    rows = []
    for s in strats + ["bench_spy"]:
        for b in ["bench_6040", "a_static"]:
            if s != b:
                rows.append({"strategy": s, "vs": b, **bootstrap_sharpe_diff(ex[s], ex[b])})
    pd.DataFrame(rows).to_csv(dst / "significance.csv", index=False)

    # 1b. crisis-loss claim: CVaR 5% (addendum 3)
    rows = []
    for s in strats + ["bench_spy"]:
        for b in ["bench_6040", "a_static"]:
            if s != b:
                rows.append({"strategy": s, "vs": b, "cvar_strategy": cvar(mr[s].dropna().values),
                             "cvar_vs": cvar(mr[b].dropna().values), **bootstrap_cvar_diff(mr[s], mr[b])})
    pd.DataFrame(rows).to_csv(dst / "cvar_test.csv", index=False)

    # 2. deflated Sharpe
    log = pd.read_csv(out_root / "experiments_log.csv")
    n, var = trials_from_log(log, "dev")
    pd.DataFrame({s: deflated_sharpe(ex[s], n, var) for s in strats + ["bench_6040", "bench_spy"]}).T \
        .to_csv(dst / "deflated_sharpe.csv")

    # 3. calendar-year returns
    yearly_returns(mr).to_csv(dst / "yearly_returns.csv")

    # 4. regime profile (live K-Means decisions)
    sig = pd.read_csv(src / "signals_b_kmeans.csv", index_col=0, parse_dates=True)
    regime_profile(data["panel"].loc[start:end], sig["regime"].loc[start:end], FEATURES) \
        .to_csv(dst / "regime_profile.csv")

    # 5. professional peers
    if (Path(raw) / "peers.csv").exists():
        px = load_peers(Path(raw))
        pm = px.resample("ME").last().pct_change()
        factors = data["monthly"][["SPY", "IEF", "GLD", "CASH"]]
        rows, styles = {}, []
        for t in PEERS:
            r = pm[t].dropna()
            r = r.loc[max(pd.Timestamp(start), r.index[0]):end]
            if len(r) < 24:
                continue
            rows[t] = {"name": PEERS[t], "first_month": r.index[0].date(), **summary(r, rf)}
            st = rolling_style(pm[t].loc[:end], factors.loc[:end]).loc[start:end]
            st["fund"] = t
            styles.append(st)
        for s in strats + ["bench_6040"]:
            rows[s] = {"name": s, "first_month": mr[s].dropna().index[0].date(), **summary(mr[s].dropna(), rf)}
        pd.DataFrame(rows).T.to_csv(dst / "peers_summary.csv")
        if styles:
            pd.concat(styles).to_csv(dst / "peers_style.csv")
    print(f"evaluation written to {dst}")


if __name__ == "__main__":
    p = args()
    p.add_argument("--period", choices=["dev", "oos"], default="dev")
    a = p.parse_args()
    run(a.period, a.raw, a.out)
