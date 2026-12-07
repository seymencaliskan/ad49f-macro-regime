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
    path = out / "experiments_log.csv"
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "git", "name", "period", "config", *metrics.keys()])
        w.writerow([dt.datetime.now().isoformat(timespec="seconds"), git_hash(), name, period,
                    repr(cfg) if cfg is not None else "", *[round(v, 6) for v in metrics.values()]])
