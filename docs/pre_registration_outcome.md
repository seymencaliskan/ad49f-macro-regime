# Outcome of the pre-registered changes (development sample 2005-2016 only)

Applied exactly as written in `pre_registration.md` (commit `d321632`), by `scripts/prereg_dev.py`.
Full numbers: `results/dev/prereg_decisions.json`, `results/dev/emergency_grid_halve_spy.csv`, `results/experiments_log.csv`.

**Change B, HMM persistence filter (0.70): rejected by the rule.**
Turnover did not fall (1.80 -> 1.81) and Sharpe fell 0.69 -> 0.66. Report-only thresholds 0.60 / 0.80 gave the
same picture. Our diagnosis was wrong: HMM turnover comes from the monthly re-fit re-estimating the regime
weights, not from the regime label flipping. Version c stays unfiltered.

**Change A, new emergency rule (halve SPY): adopted.**
Version d is built on K-Means (dev Sharpe 0.84 vs HMM 0.69). Best grid point by Calmar: VIX > 40 or credit
spread +0.3 pp in a week. Dev: Sharpe 0.90, max drawdown -12.8%, Calmar 0.62 (old rule 0.54), 10 emergency
trades in 12 years, turnover 1.16/yr. VIX 35 gives almost the same (Calmar 0.62); VIX 25 fires 39 times and
hurts (Calmar 0.49), so the threshold matters and is a real overfitting risk to mention in the report.

**Final versions for the out-of-sample run:** a) static, b) K-Means k=3, c) HMM k=3 unfiltered,
d) K-Means + halve-SPY emergency (VIX 40, credit 0.3). Superseded variants (old emergency rule, filtered HMM)
and all robustness variants are also reported out of sample.

## Version e (addendum): d + 10-month trend filter on SPY

Development sample 2005-2016, 7 bps costs (`results/dev/summary.csv`):

| | Sharpe | Max drawdown | Calmar | Turnover / yr |
|---|---|---|---|---|
| d) K-Means + emergency | 0.90 | -12.8% | 0.62 | 1.16 |
| e) d + trend filter | 0.87 | **-7.1%** | **1.03** | 1.22 |

The filter held SPY in T-bills for 29 of 144 months, mostly Dec 2007 - May 2009. It cut the worst drawdown
almost in half at the cost of a little return (CAGR 7.9% -> 7.3%) from false alarms in 2010, 2011 and 2015-16
("whipsaws": the filter sells, then the market recovers). Version e is reported alongside a-d out of sample;
it does not replace the pre-registered primary strategy (b).
