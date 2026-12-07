"""THE out-of-sample run (2017-2025). Run it ONCE, after all design choices are frozen.

It refuses to run a second time (results/oos/LOCK). Everything it produces is committed as is,
good or bad. Outputs:
  summary_dev.csv / summary_oos.csv       metrics per version and benchmark, base costs (7 bps)
  cost_sensitivity_oos.csv                same at 0 / 10 / 25 bps total cost
  returns_by_regime_oos.csv               average monthly return of each asset/strategy per regime
  monthly_returns.csv, signals_*.csv      raw material for the report and the dashboard
"""
import datetime as dt
import sys
from pathlib import Path

import pandas as pd
from common import BENCH, args, final_versions, git_hash, log_experiment

from macroregime.config import Config
from macroregime.pipeline import evaluate, load_all, run_benchmark, run_variant

COSTS_BPS = [0, 7, 10, 25]


def main():
    p = args()
    p.add_argument("--confirm", action="store_true", help="required: I understand this runs once")
    p.add_argument("--force", action="store_true", help="ignore the lock (tests only)")
    a = p.parse_args()
    out = Path(a.out) / "oos"
    dev = Path(a.out) / "dev"
    lock = out / "LOCK"
    if not a.confirm:
        sys.exit("Add --confirm. This is the one-time out-of-sample run.")
    if lock.exists() and not a.force:
        sys.exit(f"Out-of-sample already run: {lock.read_text()}")
    versions, superseded = final_versions(dev)   # fails if the pre-registered dev step was not run
    out.mkdir(parents=True, exist_ok=True)
    lock.write_text(f"run at {dt.datetime.now().isoformat(timespec='seconds')} on commit {git_hash()}\n")

    base = Config()
    data = load_all(Path(a.raw), base)
    (out / "versions_used.txt").write_text("\n".join(f"{k}: {v!r}" for k, v in
                                                      {**versions, **superseded}.items()))
    periods = {"dev": ("2005-01-01", base.dev_end), "oos": ("2017-01-01", base.oos_end)}

    summaries = {p: {} for p in periods}
    sens, monthly, regimes = {}, {}, {}
    for name, cfg in versions.items():
        sig = None
        for bps in COSTS_BPS:
            sim = run_variant(cfg, data, base.oos_end, cost=bps / 1e4, signals=sig)
            sig = sim["signals"]
            for per, (s, e) in periods.items():
                m = evaluate(sim, data, s, e)
                if bps == 7:
                    summaries[per][name] = m
                    log_experiment(Path(a.out), name, cfg, per, m)
                if per == "oos":
                    sens[(name, bps)] = m
            if bps == 7:
                monthly[name] = sim["monthly"]
                sim["signals"].to_csv(out / f"signals_{name}.csv")
                regimes[name] = sim["signals"]["regime"]
        print("done", name)
    for name, w in BENCH.items():
        for bps in COSTS_BPS:
            sim = run_benchmark(w, data, base.backtest_start, base.oos_end, bps / 1e4,
                                rebalance=(name != "bench_spy"))
            for per, (s, e) in periods.items():
                m = evaluate(sim, data, s, e)
                if bps == 7:
                    summaries[per][name] = m
                    log_experiment(Path(a.out), name, None, per, m)
                if per == "oos":
                    sens[(name, bps)] = m
            if bps == 7:
                monthly[name] = sim["monthly"]

    for per in periods:
        pd.DataFrame(summaries[per]).T.to_csv(out / f"summary_{per}.csv")
    s = pd.DataFrame(sens).T
    s.index.names = ["strategy", "cost_bps"]
    s.to_csv(out / "cost_sensitivity_oos.csv")
    mr = pd.DataFrame(monthly)
    mr.to_csv(out / "monthly_returns.csv")

    # returns by regime (regime decided at month-end t, return earned in month t+1)
    assets = data["monthly"][["SPY", "IEF", "GLD", "CASH"]]
    rows = []
    for name, reg in regimes.items():
        if reg.isna().all():
            continue
        nxt = pd.concat([assets, mr[name].rename("strategy")], axis=1).shift(-1)
        j = pd.concat([reg.rename("regime"), nxt], axis=1, join="inner").loc["2016-12-31":].dropna()
        g = j.groupby("regime").agg(["mean", "count"])
        for r_, row in g.iterrows():
            rows.append({"model": name, "regime": int(r_), "months": int(row[("SPY", "count")]),
                         **{c: row[(c, "mean")] for c in ["SPY", "IEF", "GLD", "CASH", "strategy"]}})
    pd.DataFrame(rows).to_csv(out / "returns_by_regime_oos.csv", index=False)

    # every robustness variant and every superseded version is also reported out of sample
    from robustness_dev import variants
    rob = {}
    for vname, cfg in list(variants()) + list(superseded.items()):
        sim = run_variant(cfg, data, base.oos_end)
        for per, (s_, e_) in periods.items():
            m = evaluate(sim, data, s_, e_)
            rob[(vname, per)] = m
            log_experiment(Path(a.out), vname, cfg, per, m)
    r = pd.DataFrame(rob).T
    r.index.names = ["variant", "period"]
    r.to_csv(out / "robustness_oos.csv")
    print(pd.DataFrame(summaries["oos"]).T.round(3).to_string())

    # pre-registered evaluation (addendum 2)
    import evaluate as evaluation_script   # not "evaluate": that name is the metrics function above
    evaluation_script.run("oos", a.raw, a.out)


if __name__ == "__main__":
    main()
