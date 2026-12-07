"""Development-sample run (2005-2016). Safe to run as often as needed: it never touches 2017+."""
import time
from pathlib import Path

import pandas as pd
from common import BENCH, VERSIONS, args, final_versions, log_experiment

from macroregime.config import Config
from macroregime.pipeline import evaluate, load_all, run_benchmark, run_variant


def main():
    a = args()
    a.add_argument("--versions", default="a_static,b_kmeans,c_hmm")
    a = a.parse_args()
    out = Path(a.out) / "dev"
    out.mkdir(parents=True, exist_ok=True)
    versions = dict(VERSIONS)
    if (out / "prereg_decisions.json").exists():   # after the pre-registered step: final a-d
        versions, _ = final_versions(out)
        a.versions = ",".join(versions)
    base = Config()
    data = load_all(Path(a.raw), base)
    data["panel"].to_csv(out / "feature_panel.csv")
    start, end = "2005-01-01", base.dev_end
    rows, monthly = {}, {}
    for name in a.versions.split(","):
        cfg = versions[name]
        t0 = time.time()
        sim = run_variant(cfg, data, end)
        m = evaluate(sim, data, start, end)
        rows[name], monthly[name] = m, sim["monthly"]
        sim["signals"].to_csv(out / f"signals_{name}.csv")
        log_experiment(Path(a.out), name, cfg, "dev", m)
        print(f"{name}: Sharpe {m['Sharpe']:.2f} MaxDD {m['MaxDD']:.1%}  ({time.time()-t0:.0f}s)")
    for name, w in BENCH.items():
        sim = run_benchmark(w, data, base.backtest_start, end, base.total_cost,
                            rebalance=(name != "bench_spy"))
        m = evaluate(sim, data, start, end)
        rows[name], monthly[name] = m, sim["monthly"]
        log_experiment(Path(a.out), name, None, "dev", m)
    table = pd.DataFrame(rows).T
    table.to_csv(out / "summary.csv")
    pd.DataFrame(monthly).to_csv(out / "monthly_returns.csv")
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
