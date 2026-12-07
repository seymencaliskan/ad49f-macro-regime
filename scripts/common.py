import argparse
import csv
import datetime as dt
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from macroregime.config import RAW_DIR, RESULTS_DIR, Config  # noqa: E402

VERSIONS = {
    "a_static": Config(model="static"),
    "b_kmeans": Config(model="kmeans"),
    "c_hmm": Config(model="hmm"),
}


def final_versions(dev_dir: Path) -> dict:
    """Versions a-d after the pre-registered decisions (results/dev/prereg_decisions.json),
    plus the superseded variants, which are still reported."""
    import json
    dec = json.loads((dev_dir / "prereg_decisions.json").read_text())
    c = VERSIONS["c_hmm"].with_(hmm_persistence=dec["hmm_persistence"]["threshold_tested"]
                                if dec["hmm_persistence"]["keep_filter"] else 0.0)
    vd = dec["version_d"]
    base = VERSIONS["b_kmeans"] if vd["base_model"] == "b_kmeans" else c
    d = base.with_(emergency=True, emergency_rule="halve_spy", emergency_vix=vd["emergency_vix"],
                   emergency_credit_jump=vd["emergency_credit_jump"])
    main = {"a_static": VERSIONS["a_static"], "b_kmeans": VERSIONS["b_kmeans"], "c_hmm": c,
            "d_emergency": d, "e_trend": d.with_(trend_filter=True)}
    old = json.loads((dev_dir / "emergency_choice.json").read_text())
    superseded = {
        "c_hmm_unfiltered" if c.hmm_persistence else "c_hmm_persist0.7":
            VERSIONS["c_hmm"].with_(hmm_persistence=0.0 if c.hmm_persistence else 0.7),
        "d_old_stress_weights": VERSIONS[old["base_model"]].with_(
            emergency=True, emergency_rule="stress_weights", emergency_vix=old["emergency_vix"],
            emergency_credit_jump=old["emergency_credit_jump"]),
    }
    return main, superseded


BENCH = {"bench_6040": {"SPY": 0.6, "IEF": 0.4}, "bench_spy": {"SPY": 1.0}}


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default=str(RAW_DIR), help="raw data folder (tests use synthetic data)")
    p.add_argument("--out", default=str(RESULTS_DIR))
    return p


def git_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "nogit"


def log_experiment(out: Path, name: str, cfg, period: str, metrics: dict):
    """Every variant ever run is appended here: this is the honest record of what we tried."""
    keys = ["CAGR", "Vol", "Sharpe", "Sortino", "MaxDD", "Calmar", "Months", "Turnover/yr"]
    metrics = {k: metrics.get(k, float("nan")) for k in keys}   # fixed schema
    path = out / "experiments_log.csv"
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "git", "name", "period", "config", *metrics.keys()])
        w.writerow([dt.datetime.now().isoformat(timespec="seconds"), git_hash(), name, period,
                    repr(cfg) if cfg is not None else "", *[round(v, 6) for v in metrics.values()]])
