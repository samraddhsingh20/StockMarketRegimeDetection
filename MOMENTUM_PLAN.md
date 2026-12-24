# Test plan: regimes to avoid momentum crashes

Written and committed on 24 December 2026, before any momentum return after 1989, or any momentum return
outside the US, was used for anything here. Only dates, gaps and the largest daily move were checked.

## Why this test

Earlier tests asked regimes to time the stock market, and gains were small. The HMM finds volatile, falling markets, and
such markets don't reliably earn less. The momentum factor (long past winners, short past losers) is different: its worst losses cluster when a
falling, volatile market rebounds. So there is a reason for regimes to help here.

**This idea is not new.** Barroso and Santa-Clara (2015) and Daniel and Moskowitz (2016) published it, using data that overlaps
the test below. The test data is new to this project, not to the world. That makes a good result less surprising.

## Data already used, and data left

| Data | Status |
|---|---|
| SPY from 1993, stocks/bonds/gold from 1990, US market and 12 industries from 1926, 20 country funds to April 2020 | Used |
| US momentum factor, 1926 to 1989 | **Development here** |
| Momentum factors of Europe, Japan and Asia Pacific without Japan, 1990 to August 2025 | **Main test, once** |
| US momentum factor, 1990 to August 2025 | **Second test, once** |
| Commodity futures, currencies and other countries' indices from 2005 | Untouched, for a later round |

All momentum data is from the Kenneth French library.

## The version

- Four HMMs, fitted on US data only, refitted every five years on all earlier data. They have 2 or 3 regimes and see the
  factor's return and volatility, the market's 200-day trend and volatility, and in two of them the factor's own trend.
  Every input is in units of its own trailing five-year volatility.
- Each regime has an average factor return and variance two days ahead, from US training data. Filtered probabilities
  turn these into a forecast. **Exposure = forecast mean / forecast variance**, relative to its training average, between 0
  and 1.5. The four exposures are averaged.
- A signal from one close is traded at the next close. 20 bps per unit of exposure change (two legs), and no trade for changes
  under 0.1.

**How it was chosen.** 233 versions were run on US momentum 1936-1989 (`scripts/momentum_develop.py`). This one scored 0.83 against
0.63 for the unmanaged factor (1.31x). One single model scored slightly more (0.84), and the average was preferred because it
depends less on one specification. No rule without an HMM beat the unmanaged factor there. The best was volatility scaling (0.97x), so
it is the control.

## Measures and pass marks

- **Benchmark:** the same momentum factors, held at a constant exposure of 1.
- **Headline:** Sharpe of the equal-weight pool of the three regions, divided by the Sharpe of the same pool unmanaged.
- "**1.5x**" is supported if the headline is at least 1.5.
- **Significant** if the 95% bootstrap interval of the Sharpe difference is above zero. This is the third single-shot test in
  this repository, so a stricter 98.3% interval is reported too.
- **Credited to the HMM** only if it also beats volatility scaling.
- The US from 1990 is reported the same way, whatever it shows.

**Not modelled:** the cost of trading the factor itself, borrowing shares to short, and taxes. The benchmark leaves these out too, so
both Sharpes are higher than an investor would get.
