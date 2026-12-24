# Research plan: regime-aware allocation

Written and committed before any strategy below was run (24 December 2026). The question is how much
a hidden Markov model can improve risk-adjusted return when it steers a stock, bond and gold portfolio
rather than only switching stocks on and off. The target is twice the Sharpe ratio of SPY. It is a
target, not a rule for choosing what to report.

## Periods

| Period | Use |
|---|---|
| April 1990 to December 1997 | First training window |
| 1998 to 2012 | Development: every choice is made here |
| 2013 to September 2026 | Final test: the chosen version is run on it **once** |

The final period is not perfectly clean. The SPY-only strategy in PROTOCOL.md was already run on it,
and the author knows the broad history (weak bonds in 2022, strong gold from 2024). No portfolio
strategy has been run on it, and nothing here will be changed after seeing it.

## Fixed in advance

- Yearly refits on an expanding window, 3 EM restarts, filtered probabilities only.
- The covariance forecast for tomorrow mixes the regime covariances using tomorrow's predicted
  regime probabilities. Regime means are not used as return forecasts, because they are too noisy.
- Decided at the close, earned the next day. 5 bps per unit of turnover in each asset. The portfolio
  trades only when the total change in weights is above 10%.
- Long only. Borrowing, if any, costs the T-bill rate plus 0.5% a year.

## Choices searched (216 versions)

| Choice | Options |
|---|---|
| Assets | stocks; stocks and bonds; stocks, bonds and gold |
| What the HMM sees | asset returns; asset returns and the daily change in log VIX |
| Number of regimes | 2; 3 |
| Weights | inverse volatility; equal risk contribution; minimum variance (one asset: always 100%) |
| Volatility scaling | off; exposure = historical median forecast volatility / today's forecast, capped at 1.5 |
| Trend filter | off; hold an asset only if it beat cash over the past 252 days |
| Stress cut | off; multiply the stock weight by 1 - P(most volatile regime tomorrow) |

Inverse volatility and equal risk contribution are identical for two assets, so the pair is counted once
for "stocks and bonds": 2 x 2 x 2^3 x (1 + 2 + 3) = 192. The controls below
add 6 x 4 = 24, which gives 216.

**Selection rule.** Score each HMM version by the average development Sharpe of itself and every version that
differs from it in exactly one choice. The highest score wins. This favours a broad good region over a
lucky point.

**Controls.** The same portfolio engine with no HMM: an exponentially weighted covariance (decay 0.97) in place
of the regime forecast. Choices: assets, weights, volatility scaling and trend filter.

## Reported whatever they show

1. The winner's net Sharpe on the final period and its ratio to SPY buy and hold.
2. The same against a fixed mix of the same assets at equal weights, and against the no-HMM control with
   the winner's other settings. **This last one shows what the HMM itself adds.**
3. Bootstrap intervals for each difference.
4. The deflated Sharpe ratio for the development result, counting all versions tried.
5. The combined 1998 to 2026 figures, labelled as partly in-sample.

## Amendment, after round 1 and before any use of the final period

Round 1 (`reports/research_round1.csv`, development period only) chose a 3-state HMM with minimum
variance weights, development Sharpe 0.87. The best controls without an HMM scored 0.94 to 0.97, so
the regime covariance on its own is a worse risk forecast than a simple exponentially weighted one. A
likely reason: a regime model can only move between two or three fixed covariances and knows nothing
about slow drift, while the weighted average follows drift but reacts late.

Round 2 adds one choice, **blend**: on = average the regime covariance and the exponentially weighted
covariance. This doubles the HMM versions to 384. With the controls, **408 versions** are counted from
here on. The selection rule, controls, periods and costs are unchanged, and this is the last round.
