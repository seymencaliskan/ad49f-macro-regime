# Macro Regime Asset Allocation (AD49F term project)

Seymen Çalışkan, Emre Çakır. Academic exercise, paper trading only, not investment advice.

Each month we classify the US economy into k macro regimes (K-Means vs. Gaussian HMM) from six
indicators and hold a regime-specific mix of SPY / IEF / GLD / T-bills. See `docs/` and the report.

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env               # add your FRED API key
python scripts/download_data.py    # -> data/raw/ (committed, so later runs are offline); or the download-data GitHub Action
pytest -q                          # formula checks + no-look-ahead tests
python scripts/run_dev.py          # versions a-c and benchmarks, 2005-2016 only
python scripts/robustness_dev.py   # k=3/4, drop-one-indicator, 2005-2016 only
python scripts/calibrate_emergency_dev.py   # original version d thresholds, 2005-2016 only
python scripts/prereg_dev.py       # pre-registered changes (docs/pre_registration.md), 2005-2016 only
python scripts/run_dev.py          # re-run: now builds final versions a-e from results/dev/prereg_decisions.json
python scripts/evaluate.py --period dev     # significance, deflated Sharpe, CVaR, regimes, peer funds
python scripts/run_oos.py --confirm         # ONE-TIME 2017-2025 test (locks itself, then runs evaluate --period oos)
python scripts/build_notebook.py && jupyter nbconvert --to notebook --execute --inplace analysis.ipynb
```

## Looking at the results

`analysis.ipynb` reads `results/` and draws the charts (wealth, drawdown, regimes, weights, robustness).
It runs no model code; open it on GitHub or in VS Code/Jupyter. Rebuild after new results with
`jupyter nbconvert --to notebook --execute --inplace analysis.ipynb`.

## Honesty rules built into the code

| Risk | What the code does | Checked by |
|---|---|---|
| Look-ahead in macro data | ALFRED vintages: value as published on the decision date; fallback (pre-ALFRED) uses a 1-month lag and is flagged | `test_vintage_respects_publication_date`, `test_panel_never_uses_unpublished_macro` |
| Look-ahead anywhere else | expanding z-scores, models re-fitted monthly on data <= t, weights from returns already realised | `test_decisions_unchanged_by_future_data` (corrupts all data after a date; decisions before it must not change) |
| HMM smoothing leak | filtered (forward) probabilities only, never Viterbi / smoothed | same test, `regimes.hmm_filtered_probs` |
| Label switching | clusters re-ordered by average VIX after every fit (0 = calm, k-1 = stress) | `regimes._order_by_stress` |
| Execution | signal at month-end, trade at next day's close | `test_execution_lag_one_day` |
| Costs | 5 bps + 2 bps slippage on every traded dollar, sensitivity 0/10/25 bps; benchmarks pay the same | `test_cost_charged_on_traded_amount` |
| Wrong formulas | Sharpe x sqrt(12), Sortino, drawdown, CAGR vs. hand-computed Excel example | `tests/test_metrics.py`, `tests/hand_examples.xlsx` |
| Data snooping | dev 2005-2016 only for all choices; OOS 2017-2025 run once (lock file); every variant appended to `results/experiments_log.csv` | `scripts/run_oos.py` |
| Survivorship | broad ETFs only | - |

## Versions

| | Rule |
|---|---|
| a | static 1/3 SPY / IEF / GLD, monthly rebalance |
| b | **primary:** K-Means (k=3) regimes, regime weights |
| c | Gaussian HMM (k=3) regimes, filtered probabilities |
| d | b + weekly emergency check (VIX > 40 or Baa-10y spread +0.3 pp in a week -> halve SPY) |
| e | d + 10-month trend filter on SPY (Faber 2007) |

Benchmarks: 60/40 SPY/IEF (monthly rebalance, same costs), SPY buy-and-hold, four real allocation funds.
Design decisions and their timing: `docs/pre_registration.md`, outcomes: `docs/pre_registration_outcome.md`.

## Layout

```
macroregime/  config, data download/loaders, point-in-time features, regimes, weights, backtest, metrics
scripts/      download, dev run, robustness, emergency calibration, one-time OOS run
tests/        unit tests, synthetic data generator, hand-computed Excel example
data/raw/     cached raw downloads
results/      dev/ and oos/ outputs, experiments_log.csv
```

## Weight rule (fixed before looking at results)

For the current regime: take all past months the current model puts in the same regime whose next-month
return is already known; per asset Sharpe of excess returns; negatives -> 0; normalise; shrink toward the
static 1/3 mix with weight n/(n+24); cap 60% per asset; the remainder is held in T-bills.
