# Out-of-sample results (2017-2025)

**Run once** on 2026-12-08 at 19:34 UTC, on the frozen commit `8898a76` (branch `pre-oos-freeze`).
`results/oos/LOCK` blocks a second run. Nothing in the model was changed after this run.
All numbers include 7 bps costs (5 bps commission + 2 bps slippage). Source files: `results/oos/`.

## 1. Headline table

| Version | CAGR | Vol | Sharpe | MaxDD | Calmar | Turnover/yr |
|---|---|---|---|---|---|---|
| a) static 1/3 | 10.9% | 8.4% | 1.00 | -16.2% | 0.67 | 0.26 |
| b) K-Means | 12.7% | 8.8% | 1.14 | -15.4% | 0.82 | 0.96 |
| c) HMM | 10.5% | 8.9% | 0.91 | -22.6% | 0.47 | 3.41 |
| d) K-Means + emergency check | 12.6% | 8.7% | 1.14 | -15.4% | 0.82 | 1.04 |
| e) d + 10-month trend filter | 11.4% | 8.2% | 1.08 | -14.8% | 0.77 | 1.40 |
| 60/40 SPY/IEF | 9.7% | 10.2% | 0.73 | -20.4% | 0.48 | 0.22 |
| SPY buy & hold | 15.0% | 15.6% | 0.83 | -23.9% | 0.63 | 0 |

## 2. Pre-registered success criteria

1. **b beats 60/40 on both Sharpe and MaxDD:** met (1.14 vs 0.73; -15.4% vs -20.4%).
2. **Regime versions (b, c, d) beat the static portfolio on Sharpe:** met for b and d, **not met for c (HMM)** (0.91 vs 1.00).

## 3. Statistical tests (pre-registered, addenda 2-3)

- Sharpe difference, paired block bootstrap (one-sided p):
  - b vs 60/40: +0.41, p = 0.059.
  - b vs static: +0.14, p = 0.085.
  - Neither is significant at 5%.
- Tail risk (CVaR 5%, the average of the worst 5% of months):
  - b vs 60/40: +1.8 pp better, p = 0.003, **significant**.
  - b vs static: p = 0.09, not significant.
- Deflated Sharpe Ratio of b, with 74 trials: 0.998. The result survives the number of experiments we tried.
- Costs: Sharpe of b is 1.15 at 0 bps and 1.12 at 25 bps, so costs do not change the conclusion. HMM is more sensitive (0.94 to 0.84) because it trades about 3.4× per year.

## 4. Peer funds (2017-2025)

Sharpe ratios: MALOX 0.54, PAAIX 0.45, ABRZX 0.20, VBIAX (Vanguard 60/40) 0.69. Every version of our strategy, including the static portfolio, has a higher Sharpe than all four funds. This comparison favours us: fund returns are net of fees, and the funds cannot hold 60% gold.

## 5. Diagnostics (NOT pre-registered, read with care)

These checks were done **after** seeing the OOS results. They help explain the numbers but are not tests.

- **Where the edge comes from.**
  - Up to 2023, Sharpe ratios are: b 0.70, static 0.69, 60/40 0.64, SPY 0.73.
  - Most of the OOS advantage therefore comes from 2024-2025. In those years the model held gold at the 60% cap, and GLD rose about 64% in 2025 (b returned +42% that year).
  - This is a concentrated bet that happened to pay off, not a proven repeatable skill.
- **2022 protection was real.** b lost 9.5%, against 16.6% for 60/40 and 18.2% for SPY. That year stocks and bonds fell together, so the classic 60/40 hedge failed; gold and cash helped.
- **The emergency check did nothing in OOS.** d is almost identical to b. The trend filter (e) cut drawdown slightly but also cut return.
- **HMM was unstable.** Robustness variants ranged from 0.78 to 1.16 Sharpe; K-Means variants ranged from 1.02 to 1.14.
- **The COVID crash was recognised.** The stress regime (regime 2) was active for 5 months in OOS, matching the 2020 shock.

## 6. Limitations

- Only 108 months of OOS data. Sharpe differences of about 0.1-0.4 cannot be separated from luck at the 5% level.
- There are three assets and a 60% cap per asset, so a single asset (gold) can dominate results.
- Regime labels are learned on macro data that is often revised. ALFRED vintages reduce this problem but cannot remove it for series with sparse vintage history; there, a 1-month publication lag was used.
- Fund comparisons are net of fees; our backtest only charges trading costs.

## 7. Conclusion

The simple K-Means regime model (b) met both pre-registered criteria. Its clearest, statistically significant benefit is **smaller tail losses than 60/40**. Its higher Sharpe is encouraging but not statistically significant, and it relies heavily on the 2024-25 gold rally. The HMM and the crisis add-ons (d, e) did not add value out of sample.

## 8. Scorecard

| Area | Verdict | Evidence (OOS 2017-2025) |
|---|---|---|
| Risk-adjusted return vs 60/40 | Success | Sharpe 1.14 vs 0.73 |
| Drawdown control | Success | MaxDD -15.4% vs -20.4% (60/40), -23.9% (SPY) |
| Tail risk (bad months) | Success, significant | CVaR 5% better by 1.8 pp, p = 0.003 |
| 2022 stock-bond crash | Success | -9.5% vs -16.6% (60/40) |
| Costs and implementability | Success | Sharpe 1.15 at 0 bps, 1.12 at 25 bps; ~1 trade round per year |
| Beating peer funds | Success (with caveats) | Sharpe of every fund 0.20-0.69 |
| Statistical significance of Sharpe | Not achieved | p = 0.06 vs 60/40, 0.085 vs static |
| Clear edge over a simple 1/3 portfolio | Weak | Sharpe 1.14 vs 1.00; equal CAGR 2017-2023 |
| Total return vs stocks | Failure | 12.7%/yr vs 15.0% for SPY |
| Diversification | Weakness | Average 47% gold, at the 60% cap in 2023-25 |
| Timing of the edge | Weakness | Ahead of 60/40 only after 2024 (gold rally) |
| HMM model (c) | Failure | Below static (0.91 vs 1.00), MaxDD -22.6%, 3.4 trades/yr |
| Emergency check (d) | No effect | d ≈ b |
| Trend filter (e) | Mixed | Slightly lower drawdown, lower return |
