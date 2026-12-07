"""Set the weekly emergency-check thresholds (version d) on 2005-2016 ONLY.
Base model = whichever of K-Means / HMM had the higher dev Sharpe in results/dev/summary.csv.
Objective (fixed in advance): highest dev Calmar ratio, because the strategy's goal is smaller
drawdowns. All grid points are logged."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from common import VERSIONS, args, log_experiment

from macroregime.config import Config
from macroregime.pipeline import evaluate, load_all, run_variant

VIX_GRID = [25.0, 30.0, 35.0, 40.0, 45.0]
CREDIT_GRID = [0.3, 0.5, np.inf]


def main():
    a = args().parse_args()
    out = Path(a.out) / "dev"
    summ = pd.read_csv(out / "summary.csv", index_col=0)
    best = summ.loc[["b_kmeans", "c_hmm"], "Sharpe"].idxmax()
    base_cfg = VERSIONS[best]
    data = load_all(Path(a.raw), Config())
    rows = []
    for v in VIX_GRID:
        for c in CREDIT_GRID:
            cfg = base_cfg.with_(emergency=True, emergency_vix=v, emergency_credit_jump=c)
            m = evaluate(run_variant(cfg, data, cfg.dev_end), data, "2005-01-01", cfg.dev_end)
            log_experiment(Path(a.out), f"d_emergency_vix{v}_cr{c}", cfg, "dev", m)
            rows.append({"vix": v, "credit_jump": c, **m})
            print(f"VIX>{v} credit+{c}: Calmar {m['Calmar']:.2f} Sharpe {m['Sharpe']:.2f} MaxDD {m['MaxDD']:.1%}")
    df = pd.DataFrame(rows)
    df.to_csv(out / "emergency_grid.csv", index=False)
    pick = df.loc[df["Calmar"].idxmax()]
    choice = {"base_model": best, "emergency_vix": float(pick["vix"]),
              "emergency_credit_jump": float(pick["credit_jump"])}
    (out / "emergency_choice.json").write_text(json.dumps(choice, indent=2))
    print("chosen:", choice)


if __name__ == "__main__":
    main()
