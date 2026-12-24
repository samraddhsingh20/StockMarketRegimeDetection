# Test protocol

Written and committed before the walk-forward test was run for the first time (24 December 2026).
The git history shows this file landing before any file in `reports/`.

## What was already known

The original version of this project was reproduced first, so these numbers were seen before this
protocol was written (SPY, test window 2018-01-01 to 2023-12-31, one fit on 2000-2017):

| State inference on the test window | Strategy Sharpe | Buy and hold | Ratio |
|---|---|---|---|
| Viterbi over the whole test window (original code, dividend-adjusted prices) | 1.01 | 0.55 | 1.85x |
| Filtered probabilities, everything else unchanged | 0.68 | 0.55 | 1.23x |

The first row uses future data (see README). 2018-2023 is therefore **not** untouched data.
Data after 2023-12-31 had not been looked at by the original project or by this one.

## Primary specification

Kept as close to the original as possible so that there is little room for choice:

- SPY total return, daily. Features: log return and 14-day realised volatility.
- 2-state Gaussian HMM, full covariance, Baum-Welch with 5 restarts, states ordered by volatility.
- Expanding training window from February 1993. First test day is the first trading day of 2000.
  Refit after the last close of each year.
- Regime on day t = most likely state under the **filtered** probability P(S_t | x_1..x_t).
- Calm: 100% SPY. Stressed: 100% 3-month T-bills. Position set at close t earns day t+1.
- 5 bps per unit of one-way turnover. Sharpe ratios on returns in excess of T-bills.

## Measurements

1. **Headline:** net excess Sharpe of the strategy divided by that of buy and hold, over the full
   walk-forward period.
2. The same for two sub-periods: 2018-2023 (the original test window) and 2024 onwards (the holdout).
3. Uncertainty: paired stationary bootstrap of the Sharpe difference, and a circular-shift test
   of timing skill that keeps exposure and turnover fixed.
4. Two simple benchmarks that need no HMM: a 200-day moving average rule, and a rule that holds
   SPY when 14-day volatility is below its expanding median. Same lag and costs.

## Claim test

"1.5x Sharpe over benchmarks" is **supported** if the headline ratio is at least 1.5 and the 95%
interval of the Sharpe difference excludes zero. Otherwise it is **not supported**.

## Sensitivities

Run one at a time and all reported, whatever they show. None can replace the headline.
Execution lag 2; costs 0 and 10 bps; quarterly refits; 10-year rolling window; volatility windows
10 and 21; return-only features; 3 states (weights 1, 0.5, 0); probability weighting.
