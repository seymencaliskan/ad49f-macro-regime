"""Apply the pre-registered changes (docs/pre_registration.md) on the DEVELOPMENT sample only and
record the decisions in results/dev/prereg_decisions.json. Every run is logged."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from common import VERSIONS, args, log_experiment

from macroregime.config import Config
from macroregime.pipeline import evaluate, load_all, run_variant

PERSIST_MAIN, PERSIST_REPORT_ONLY = 0.70, [0.60, 0.80]
VIX_GRID = [25.0, 30.0, 35.0, 40.0, 45.0]
CREDIT_GRID = [0.3, 0.5, np.inf]


def main():
    a = args().parse_args()
    out_root = Path(a.out)
    out = out_root / "dev"
    base = Config()
    data = load_all(Path(a.raw), base)
    S, E = "2005-01-01", base.dev_end

    def run(name, cfg):
        sim = run_variant(cfg, data, E)
        m = evaluate(sim, data, S, E)
        m["emergencies"] = len(sim.get("emergencies", []))
        log_experiment(out_root, name, cfg, "dev", m)
        print(f"{name:34s} Sharpe {m['Sharpe']:.3f}  MaxDD {m['MaxDD']:.1%}  "
              f"Calmar {m['Calmar']:.3f}  Turnover {m['Turnover/yr']:.2f}  emerg {m['emergencies']}")
        return m

    # ---- Change B: HMM persistence filter
    hmm = {"none": run("c_hmm", VERSIONS["c_hmm"])}
    for p in [PERSIST_MAIN] + PERSIST_REPORT_ONLY:
        hmm[str(p)] = run(f"c_hmm_persist{p}", VERSIONS["c_hmm"].with_(hmm_persistence=p))
    b0, b1 = hmm["none"], hmm[str(PERSIST_MAIN)]
    keep_filter = bool(b1["Turnover/yr"] < b0["Turnover/yr"] and b1["Sharpe"] >= b0["Sharpe"] - 0.05)
    c_final = VERSIONS["c_hmm"].with_(hmm_persistence=PERSIST_MAIN if keep_filter else 0.0)
    c_m = b1 if keep_filter else b0

    # ---- which monthly model version d builds on (proposal rule: higher dev Sharpe of b, c)
    b_m = run("b_kmeans", VERSIONS["b_kmeans"])
    base_name = "b_kmeans" if b_m["Sharpe"] >= c_m["Sharpe"] else "c_hmm"
    base_cfg = VERSIONS["b_kmeans"] if base_name == "b_kmeans" else c_final

    # ---- Change A: new emergency rule, same grid, same objective (Calmar)
    rows = []
    for v in VIX_GRID:
        for c in CREDIT_GRID:
            cfg = base_cfg.with_(emergency=True, emergency_rule="halve_spy",
                                 emergency_vix=v, emergency_credit_jump=c)
            m = run(f"d_halve_vix{v}_cr{c}", cfg)
            rows.append({"vix": v, "credit_jump": c, **m})
    grid = pd.DataFrame(rows)
    grid.to_csv(out / "emergency_grid_halve_spy.csv", index=False)
    pick = grid.loc[grid["Calmar"].idxmax()]

    decisions = {
        "hmm_persistence": {
            "threshold_tested": PERSIST_MAIN,
            "baseline": {k: b0[k] for k in ["Sharpe", "MaxDD", "Turnover/yr"]},
            "filtered": {k: b1[k] for k in ["Sharpe", "MaxDD", "Turnover/yr"]},
            "report_only": {p: {k: hmm[str(p)][k] for k in ["Sharpe", "Turnover/yr"]} for p in PERSIST_REPORT_ONLY},
            "rule": "keep if turnover falls and Sharpe drops by at most 0.05",
            "keep_filter": keep_filter,
        },
        "version_d": {
            "base_model": base_name,
            "rule": "halve_spy",
            "emergency_vix": float(pick["vix"]),
            "emergency_credit_jump": float(pick["credit_jump"]),
            "dev": {k: float(pick[k]) for k in ["Sharpe", "MaxDD", "Calmar", "Turnover/yr", "emergencies"]},
        },
    }
    (out / "prereg_decisions.json").write_text(json.dumps(decisions, indent=2))
    print(json.dumps(decisions, indent=2))


if __name__ == "__main__":
    main()
