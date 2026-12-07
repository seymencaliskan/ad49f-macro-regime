"""Robustness on the development sample: k = 3 vs 4, and dropping each indicator in turn.
Every run is logged in results/experiments_log.csv."""
from pathlib import Path

import pandas as pd
from common import args, log_experiment

from macroregime.config import ALL_FEATURES, Config
from macroregime.pipeline import evaluate, load_all, run_variant


def variants():
    for model in ["kmeans", "hmm"]:
        for k in [3, 4]:
            yield f"{model}_k{k}", Config(model=model, k=k)
        for f in ALL_FEATURES:
            yield f"{model}_k3_drop_{f}", Config(model=model, k=3,
                                                 features=tuple(x for x in ALL_FEATURES if x != f))


def main():
    a = args().parse_args()
    out = Path(a.out) / "dev"
    out.mkdir(parents=True, exist_ok=True)
    base = Config()
    data = load_all(Path(a.raw), base)
    rows = {}
    for name, cfg in variants():
        m = evaluate(run_variant(cfg, data, base.dev_end), data, "2005-01-01", base.dev_end)
        rows[name] = m
        log_experiment(Path(a.out), name, cfg, "dev", m)
        print(f"{name:32s} Sharpe {m['Sharpe']:.2f}  MaxDD {m['MaxDD']:.1%}")
    pd.DataFrame(rows).T.to_csv(out / "robustness.csv")


if __name__ == "__main__":
    main()
