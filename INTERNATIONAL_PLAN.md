# Test plan: regimes learned on US history, tested on 20 other countries

Written and committed on 24 December 2026, before any strategy below was run and before any result on
the country funds was computed. Only their dates, gaps and extreme values were checked.

## Why a new test

The US market from 1993 and the stock, bond and gold data have both been used up by earlier studies.
Two things are still unused: US returns before 1993, and other countries' stock markets.

## Data

| Role | Data | Period used |
|---|---|---|
| Development: all choices | US market and 12 US industries (Kenneth French) | 1926 to 1995, results from 1936 |
| **Main test, run once** | 20 iShares country funds, dividends included, in dollars | 1998 to 1 April 2020, where the file ends |
| Second test, already seen by earlier studies | US market | 1996 to October 2026 |

The main test is later in time than development *and* on different markets. Limits: these markets move
with the US market, whose broad history is known to everyone, and the 20 are the country funds
launched by 2000 that are in the data file, so funds that later closed are missing.

## Strategy

One HMM learns regimes from the US market up to the refit date, every five years on an expanding
window. It is then applied unchanged to each market, whose inputs are divided by that market's own trailing
five-year volatility. The regime forecast sets how much of the market to hold, from 0 to 1.5. The rest
earns T-bills, and borrowing costs T-bills plus 0.5% a year.

Fixed: filtered probabilities; a signal from one close is traded at the **next** close (lag 2); 10 bps per
unit of turnover; no trade unless the target moves by more than 0.2; 3 EM restarts.

| Choice | Options |
|---|---|
| What the HMM sees | return and 21-day volatility; the same plus a 200-day trend score |
| Regimes | 2; 3 |
| Signal | none; P(not the most volatile regime); 1 if forecast return is above cash; forecast return / forecast variance |
| Volatility scaling | off; on (historical median forecast volatility / today's forecast) |

"None" without scaling is buy and hold, so there are 2 x 2 x 7 = **28 versions**. A regime's forecast return is the
average US excess return two days after days in that regime, within the training window.

**Selection.** For each version, average two Sharpe gains over buy and hold on 1936-1995: on the US market, and on the
equal-weight pool of 12 industries. The score is the mean of that over the version and those that differ in
exactly one choice. The highest score wins.

**Controls without an HMM** (5 versions, 21-day volatility in place of the forecast): volatility scaling only;
hold when volatility is below its historical median, with and without scaling; hold when the trend score is
positive, with and without scaling. The control with the best development gain goes into the test too.

## What is measured in the main test

- **Benchmark:** buy and hold of the same 20 funds, equal-weighted daily. It is the return an investor would get
  from the same markets without the model.
- **Headline:** Sharpe of the equal-weight pool of the 20 strategies divided by the Sharpe of that benchmark.
- 95% bootstrap interval of the Sharpe difference, and the number of countries where the strategy wins.
- The best control, tested the same way.

## Pass marks

- "**1.5x over buy and hold**" is supported if the headline is at least 1.5.
- It is called **statistically significant** only if the 95% interval of the difference is above zero.
- The gain is credited **to the HMM** only if it also beats the best control.

The result is reported whatever it is. No second version will be run on the country funds.

## Outcome (added after the test)

- Development: no version beat buy and hold by much on 1936-1995. The chosen one (3 regimes, trend input,
  hold when the forecast return is above cash) gained 0.03 in Sharpe.
- Main test: **1.37x** buy and hold. The 95% interval of the difference is -0.20 to +0.40. The 1.5x mark was
  **not** reached, and the gain is not significant.
- The best control scored 1.31x, and the interval of the HMM's advantage over it includes zero.
- Process note: the choice was saved before the test, but a formatting error stopped its commit, so the
  choice and the result are in the same commit. `transfer_develop.py` stops at 1995 and reproduces the choice.
