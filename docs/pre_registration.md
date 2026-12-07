# Pre-registration: final changes before the out-of-sample test


**Status of the out-of-sample period (2017-2025):** never run. No result from 2017 onward has been seen by anyone.

The goal of this page is to fix, *in advance*, what we will still change, how we will judge it, and what is
frozen. Git history timestamps this file before the code changes and before the out-of-sample run.

## 1. What we know so far (development sample 2005-2016, 7 bps costs)

| Version | Sharpe | Max drawdown | Turnover / yr |
|---|---|---|---|
| a) static 1/3 SPY/IEF/GLD | 0.77 | -17.5% | 0.40 |
| b) K-Means, k=3 | 0.84 | -14.0% | 0.98 |
| c) HMM, k=3 | 0.69 | -15.6% | 1.80 |
| d) b + weekly emergency check (current rule) | 0.84 | -14.0% | - |
| 60/40 SPY/IEF | 0.70 | -29.1% | 0.33 |

Every run so far is in `results/experiments_log.csv` (16 robustness variants + 15 emergency-threshold
grid points). Earlier runs made before the cash-return bug fix (commit `88272e6`) were discarded
because they were wrong, not because of their results.

## 2. Two problems we diagnosed, and why

**Problem A: the emergency check (version d) does nothing.** When it fires, it switches to the
"stress regime" weights learned from past stress months. Because there are few stress months
with ETF returns before 2008, those weights are shrunk almost entirely to the static 1/3 mix, so
switching to them barely changes the portfolio. The dev result is identical for every threshold
(Calmar 0.53-0.54). This is a design flaw in the rule, not a tuning issue.

**Problem B: the HMM switches regime too often.** Turnover is 1.8x the portfolio per year, almost
twice K-Means. Filtered HMM probabilities hover near 50/50 in transition months, so the most likely
state flips back and forth and every flip costs a rebalance.

## 3. The changes (fixed now, before coding)

**Change A: new emergency rule for version d.**
- Weekly check, unchanged: on the last trading day of each week, fire if VIX > `v` OR the Baa-10y
  credit spread rose by more than `c` percentage points since the previous week's check.
- New action: when it fires, **halve the current SPY weight and move the removed half to T-bills**;
  IEF and GLD are unchanged. Trade at the next day's close at the normal cost (7 bps).
- At most once per month; the position is held until the normal month-end rebalance.
- Thresholds `v` and `c` are re-chosen on 2005-2016 only, on the *same* grid as before
  (v in {25, 30, 35, 40, 45}, c in {0.3, 0.5, none}), with the *same* objective (highest Calmar).
- Decision rule: version d uses the new rule because the old rule is mechanically inert (section 2).
  The old rule is still reported as a variant. We do **not** go back to the old rule if the new one
  looks worse on dev.

**Change B: persistence filter for the HMM (version c).**
- The HMM moves to a new regime only if the filtered probability of that regime is >= **0.70**;
  otherwise it stays in last month's regime. The same filter is applied when labelling past months
  to estimate the regime weights, so the weights and the live signal use the same rule.
- 0.70 is fixed in advance and is **not tuned**. For transparency we also report 0.60 and 0.80 on dev,
  but they cannot be selected.
- Decision rule: keep the filter if, on 2005-2016, turnover falls **and** Sharpe does not fall by more
  than 0.05 versus the unfiltered HMM (0.69). Otherwise version c stays unfiltered. Both are reported.

**Which monthly model version d is built on:** as stated in the proposal, the one with the higher dev
Sharpe between b and c (after change B).

## 4. Frozen (will not change after this page)

- Primary strategy: **b) K-Means, k = 3**, six indicators (curve, VIX, credit spread, CPI YoY,
  unemployment 3-month change, industrial production YoY). k = 4 and drop-one-indicator variants are
  robustness checks only; k = 4 is **not** promoted even though it scored higher on dev (0.95).
- Regime learning from 1990; expanding window; monthly re-fit; stress ordering by mean VIX.
- Weight rule: in-regime Sharpe, negatives to 0, shrinkage with n0 = 24 months, 60% cap, rest in T-bills.
- Execution: signal at month-end, trade at the next trading day's close.
- Costs: 5 bps + 2 bps slippage; sensitivity at 0, 10, 25 bps.
- Samples: development 2005-2016; out-of-sample 2017-01 to 2025-12, run once (`scripts/run_oos.py`
  refuses to run twice).

## 5. How the out-of-sample result will be judged (from the proposal, unchanged)

Success if, **after costs in 2017-2025**:
1. the primary strategy (b) has a **higher Sharpe and a smaller maximum drawdown than 60/40**, and
2. the regime versions (b, c, d) beat the static mix (a) on Sharpe.

We also report SPY buy-and-hold, CAGR, volatility, Sortino, Calmar, turnover, returns by regime, cost
sensitivity and every robustness variant out of sample. Results are reported in full whether they
support the strategy or not. If a coding error is found after the run, we fix it, re-run, and report
both the error and the change.

## Addendum (7 December 2026, after the changes above were evaluated, before any out-of-sample run): version e

**Motivation.** Macro data is monthly and published with a delay, so the regime model can recognise a
sudden global crisis late (the risk named in the proposal). A market-based signal can react faster. Large
crises with fast equity declines happened repeatedly before 2017 (1987, 1998, 2000-02, 2008, 2011), so a
generic crisis filter is a reasonable design choice for someone building this strategy at the end of 2016.

**Rule (taken unchanged from the literature, no parameter is tuned).** Faber (2007), *A Quantitative
Approach to Tactical Asset Allocation*: at each month-end, if SPY's total-return price is below its own
10-month simple moving average of month-end prices, the SPY target weight is moved to T-bills for the
next month; otherwise the regime weights are used unchanged. IEF and GLD are not filtered. The filter is
inactive until 10 month-end prices exist.

**Version e = version d + this trend filter.** It is an additional version: a-d and the success criteria in
section 5 are unchanged. Version e is evaluated on 2005-2016, then reported out of sample like every other
version, whatever its result. 10 months is fixed and is not varied.

## Addendum 2 (7 December 2026, before any out-of-sample run): evaluation additions

These change how results are *measured and reported*, not any trading rule. They are fixed now so that we
cannot pick the flattering statistic after seeing 2017-2025.

1. **Is the Sharpe difference real?** For each version vs 60/40 and vs the static mix: paired circular
   block bootstrap of monthly excess returns (block = 6 months, 5,000 resamples, seed 42). Reported: Sharpe
   difference, 95% interval, and the share of resamples in which the difference is <= 0 (one-sided p-value).
2. **Deflated Sharpe Ratio** (Bailey & López de Prado, 2014) for each version, using the number of distinct
   configurations in `results/experiments_log.csv` (development sample) as the number of trials and the
   variance of their Sharpe ratios. Reported as the probability that the true Sharpe is above zero after
   accounting for how much we searched.
3. **Calendar-year returns** of every version and benchmark.
4. **Regime profile:** average of each indicator in the months the live K-Means model assigned to each regime,
   with the number of months, so each regime can be described in economic terms.
5. **Professional peers** (real funds, after fees; daily prices from Yahoo): BlackRock Global Allocation
   (MALOX, global tactical allocation), PIMCO All Asset (PAAIX, macro / real-return allocation), Invesco
   Balanced-Risk Allocation (ABRZX, risk parity), and Vanguard Balanced Index (VBIAX, a real 60/40 fund).
   The list is fixed now. A fund whose data starts after January 2005 is compared from its first full month.
   For each: the same metrics as our versions, and a **returns-based style analysis** (Sharpe, 1992): rolling
   36-month regression of the fund's monthly returns on SPY, IEF, GLD and T-bills with weights >= 0 summing
   to 1, which estimates how much stock / bond / gold / cash the fund effectively held over time. Limitation:
   only funds that still exist today are on the list (survivorship bias), and the funds are global while our
   universe is US-only.

## Addendum 3 (7 December 2026, before any out-of-sample run): test of the crisis-protection claim

The strategy's stated goal (proposal, section 2) is smaller losses in bad times, not a higher Sharpe. On
2005-2016 no Sharpe difference was statistically significant, so we add one test of the actual claim:

- **Statistic:** CVaR 5% = average monthly return in the worst 5% of months (total returns, after costs).
- **Test:** for each version vs 60/40 and vs the static mix, the same paired circular block bootstrap as in
  addendum 2 (block 6 months, 5,000 resamples, seed 42) of the difference CVaR(version) - CVaR(benchmark).
  A positive difference means the version loses less in its worst months. Reported: difference, 95% interval
  and the share of resamples with difference <= 0 (one-sided p-value).
- This is the only test added. Block size, the 5% level and the benchmarks are fixed and will not be changed
  after seeing results.
