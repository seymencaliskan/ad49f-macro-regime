# Investor view of the OOS results (post-hoc, not pre-registered)

Produced by `scripts/real_world_oos.py` from the locked `results/oos/monthly_returns.csv`. The model was not re-run.
ETF prices are adjusted, so fund fees (SPY 0.09%, IEF 0.15%, GLD 0.40%; about 0.25%/yr for b) are already inside the returns. Trading costs are 7 bps. Taxes are not modelled.

## $10,000 invested at the start of 2017, end of 2025

| Version | Final value | In 2016 dollars (US CPI +34%) | Worst month | Worst 12 months | Longest time below the previous peak |
|---|---|---|---|---|---|
| a) static | $25,300 | $18,800 | -5.6% | -12.8% | 23 months |
| b) K-Means | $29,300 | $21,800 | -4.5% | -13.5% | 22 months |
| c) HMM | $24,600 | $18,300 | -6.9% | -20.6% | 30 months |
| d) emergency | $29,000 | $21,600 | -4.5% | -13.5% | 22 months |
| e) trend | $26,400 | $19,600 | -4.5% | -12.9% | 25 months |
| 60/40 | $23,100 | $17,200 | -7.4% | -16.6% | 25 months |
| SPY | $35,200 | $26,200 | -12.5% | -18.2% | 23 months |

## How it felt to hold b
- b won 4 of 9 calendar years against 60/40, and 5 of 9 against static. Over rolling 3-year windows, it beat 60/40 59% of the time, static 81%, and SPY only 14%.
- Average weights: SPY 28%, IEF 23%, GLD 47%, cash 2%. Gold was above 45% in most years and at the 60% cap in 2023-25.
- 2017-2023 annual return: b 7.8%, static 7.8%, 60/40 8.5%, SPY 13.3%. b only moved ahead in 2024-25.
- Regimes over the 108 OOS months: normal (1) 84, calm (0) 19, stress (2) 5.

## Reading
The strategy delivered what it promised on risk: shallower monthly and yearly losses than 60/40 and SPY. On return, it ended ahead of 60/40 but behind SPY. Its lead over 60/40 appeared only in 2024-25, through a large, persistent gold position. An investor would have needed to accept several years of trailing a simple 60/40 portfolio.
