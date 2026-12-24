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

## Outcome of the main test (added after it)

- **Outside the US: 1.497 times the unmanaged factor** (Sharpe 1.19 against 0.80, October 1991 to August 2025). That rounds to 1.5x, but is 0.003 short of the
  pass mark written above, so the mark was narrowly missed.
- The gain is **significant**: the 95% interval of the difference is +0.13 to +0.65, and the stricter one +0.07 to +0.71.
- **US from 1990: 1.24x** (0.49 against 0.40), not significant.
- **Not credited to the HMM alone.** Simple volatility scaling got most of the gain abroad, and more in the US (1.51x).
- Correction after the test: the volatility rule needs a year more history, and the script first counted that year as zero return.
  From October 1992, where both exist, the HMM scores 1.14, volatility scaling 1.07 and the unmanaged factor 0.76. The headline does not change.

# Round 5: trade less, and test on whole markets

Written and committed before any momentum return of stock indices or currencies from this data was computed.

**Reason.** Round 4 traded about five units of exposure a year, and costs took almost a third of the gain. Regimes last months, so a slower exposure
should lose little information and save cost.

**Development.** All data used so far. 60 versions (`scripts/momentum_refine.py`): HMM, volatility scaling or half of each; exposure smoothed over 1, 5, 10, 21 or 42 days;
no-trade band 0.1 to 0.5. **Chosen:** the HMM of round 4, unchanged, with 21-day smoothing and band 0.1. It is second to 42 days, and was preferred because it sits
in the middle of a flat region. Its development ratios (about 1.6x on data from 1990) are **not** results: that data had been seen.

**Test, once.** Momentum across 24 countries' stock indices and across 23 currencies, 2005 to December 2026, built like the French factors: long the top third by return from day -250 to
day -21, short the bottom third, equal weights. Both are scaled to equal risk and pooled. The benchmark is the same pool with constant exposure. The HMM still learns
from US momentum only. Costs and delay are as in round 4.

**Pass marks.** The Sharpe difference is the headline, because index and currency momentum may earn little, and a ratio to a small number means nothing.

- Supported if the difference is positive with a 95% interval above zero. A ratio is quoted only if the benchmark's Sharpe is at least 0.2.
- Credited to the HMM only if it beats volatility scaling with the same smoothing.
- This is the fourth single-shot test, so a 98.75% interval is reported too.

**Known limits.** Index returns leave out dividends, and currency returns leave out interest. Development on the 20 country funds suggested that country momentum was weak.
