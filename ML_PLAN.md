# Machine learning on crypto futures: the plan, written before the test

Written on 29 December 2026. No intraday price from 2024 onwards has been used in this study.

**The question.** Can a model rank coins by their next 24 hours well enough to pay for trading, long the best and short the worst, with no exposure to the market?

**Data.** 15-minute bars of every Binance USDT perpetual future since 2020, including contracts that have ended, and the funding each one paid. Prices were checked against a second source: daily closes match exactly.

**The rule** (`src/crypto_ml`)

- Every four hours, the 100 most traded coins over the past 30 days with at least 30 days of history.
- 50 features per coin from returns, position in the range, volume, buying pressure, volatility and funding, each also as a rank among the coins, plus eight that describe the market and the time.
- Boosted trees (LightGBM, 300 trees, two seeds) forecast the next 24 hours' return against the other coins, in units of the coin's volatility. Fitted on all earlier data, refitted every three months, with a gap of 32 hours between the last label's start and the first forecast.
- Positions follow the forecast divided by volatility, with zero net dollars and zero beta. At most 5% in a coin, and longs plus shorts equal capital, so there is no borrowing.
- 15% of the way to the target is traded each time, at the average price of the following hour.

**Costs.** 7 basis points a trade for the five most traded coins, 10 for the next fifteen, 15 for the rest. These are the costs of the earlier crypto study. The paper trader has measured 6 to 8 on live order books. Funding is paid and received.

**Development, July 2021 to December 2023, walk-forward** (not a result): Sharpe 2.86 after costs, 2.36 from 28-day profits, 28% a year. By year 5.9, 2.0 and 1.7. A linear model on the same features had -0.31. The best of four simple rules had 0.07.

**Tried on the way:** about 25 models and 125 backtests, all on data to 2023: horizons of 4 to 72 hours, deeper and longer trees, forgetting old data, averaging horizons, hourly trading, a market-hedged label, a neural network, and trading speeds. Net Sharpe was positive for nearly every version of the trees at normal trading speeds. With the earlier studies in this repository that is about 1,550 versions. An early version also used Binance's record of who started each trade. It did better, about 3.3, and was dropped because the live feed has no such record.

**Test, once.** 1 January 2024 to 25 December 2026.

**Pass marks**

1. Sharpe after costs above 2, from daily profits and also from 28-day profits.
2. The Sharpe's 95% interval is above zero, and so is a 99.58% interval, because this is the twelfth single-shot test in this repository.
3. Beats the linear model on the same features, with a 95% interval above zero for the difference.

**Also reported:** each year, double cost, costs of 6, 8 and 10 basis points, four hours later, only the 50 and 20 most traded coins, and the simple rules.

**Known limits, stated in advance.** The yearly Sharpe falls through development, so the edge is fading and the test may be well below 2.86. It is sensitive to cost and to speed: in development it had 1.37 at double a cheaper cost, and 2.39 against 3.76 when four hours late. The daily prices of 2024 to 2026 were used by earlier studies here with other rules, but never at this horizon and never with this model.

**Expectation.** A Sharpe between 0.5 and 2.5.

**Whatever happens, it is reported.**

## Outcome (added after the test)

Sharpe after costs, January 2024 to 25 December 2026: **0.39** from daily profits and 0.37 from 28-day profits. 5.3% a year with a worst fall of 24%.

| Pass mark | Result | Met? |
|---|---|---|
| Sharpe above 2, daily and 28-day | 0.39 and 0.37 | No |
| 95% and 99.58% intervals above zero | -0.87 to 1.71, and -1.32 to 2.25 | No |
| Beats the linear model | +1.25, interval +0.40 to +2.16 | **Yes** |

By year: 0.62, 1.81 and -1.31. At double cost -1.62, at costs of 6, 8 and 10 basis points 1.09, four hours later -0.27.

**Where the money went, a year.** Price moves earned 50% of capital. Trading cost 27% and funding 17.5%. In development funding had cost 1%.

The first attempt ran out of memory before it printed anything. The feature code then dropped coins that never enter the universe, with identical features.

# Second version

Written on 29 December 2026, after the first test and before this version was run on any day from 2024 on.

**This is a second look, not a clean test.** The first test showed what went wrong in 2024 to 2026, and that is why these changes were made. The settings were chosen only on data to 2023. A good result on 2024 to 2026 is encouraging and no more. The clean test is the live paper trading from its first day.

**Three changes**

1. The label is the return after funding, so the model learns what holding a future costs.
2. An optimiser replaces the fixed 15% step. It picks the positions with the best expected profit after risk and trading costs, with zero net dollars and zero beta. A forecast must be worth four times the cost of acting on it. Risk aversion 60.
3. Only crypto. The bars held 112 contracts that the crypto list does not, nearly all of them futures on shares, funds and metals listed in 2026.

**Development, July 2021 to December 2023:** Sharpe 4.28 and 3.21 from 28-day profits, 50% a year, worst fall 6%. By year 8.0, 3.3 and 2.6. At double cost 1.71, four hours later 3.08. The linear model with the same optimiser had 0.96. Fourteen settings of the optimiser were tried. The nine at the same costs with a risk aversion of 20 to 120 and a penalty of 3 to 5 had 3.8 to 5.0, and the middle was taken, not the best.

**What would count as good on 2024 to 2026:** a Sharpe above 2 from daily and from 28-day profits, a 95% interval above zero, and a lead over the linear model with an interval above zero.

## Outcome of the second version (added after it)

January 2024 to 25 December 2026, after strict costs: Sharpe **1.92** from daily profits and 1.79 from 28-day profits. 25.8% a year, worst fall 15%.

| Mark | Result | Met? |
|---|---|---|
| Sharpe above 2, daily and 28-day | 1.92 and 1.79 | No, just short |
| 95% interval above zero | 0.75 to 3.18 | **Yes** |
| Beats the linear model | +1.97, interval +0.72 to +3.14 | **Yes** |

By year 1.59, 2.48 and 1.83. At costs of 6, 8 and 10 basis points 2.55, at double cost 1.33, four hours later 1.32. The same forecasts without the optimiser had 0.75.

A second implementation agrees at 1.90. It took positions from a general convex solver and kept its own accounts from the raw bars. Twelve features recomputed with plain loops on 150 random rows matched.

No setting was changed after this run.

## Checks added on 31 December 2026

Nothing about the strategy changed, and no setting was chosen from these. Results are in [CRYPTO_ML.md](CRYPTO_ML.md).

- A C++ engine that sees one bar at a time took every decision again and agreed. It also showed that the research code sizes orders at the price they trade at. With sizes fixed at the decision, the Sharpe is 1.79 instead of 1.92.
- Capacity, the deflated Sharpe ratio, known factors, and the pipeline retrained five times on shuffled labels.

# Third version

Written on 31 December 2026, before this version was run on any day from 2024 on.

**This is a third look at 2024 to 2026, not a clean test.** Those years were seen twice already. Every setting below was chosen on data to 2023 and is fixed by this commit. The clean test is again live paper trading.

**The goal** is a Sharpe near 2.5 and a decision in microseconds instead of milliseconds. The version to beat is the second one, sized the way live trading has to be: 1.79.

**What changes**

1. A decision every hour instead of every four.
2. Two forecasts, 8 and 24 hours ahead, each scaled to the same spread between coins and averaged.
3. Smaller trees: four levels and 16 leaves, 300 trees for each horizon and each of two seeds, a learning rate of 0.08. The 50 rank inputs are gone, which leaves 58. A random third of the hours is used for training, because neighbouring hours are nearly the same.
4. The engine that trades also makes the training data.
5. The optimiser solves the same problem with a surer search. The old search missed its own tolerance in 7% of hourly decisions.

**What stays:** the label after funding, the 100 most traded coins, refits every quarter with a gap, risk aversion 60, a trade penalty of 4, all limits, all costs, orders sized from the close and filled at the average price of the next hour. The data now has all 669 contracts. Three with Chinese names had been missing.

**Development, July 2021 to December 2023, sized at the decision:** Sharpe 5.12, 4.14 from 28-day profits, 60% a year, worst fall 4%. By year 7.0, 5.0 and 4.1, where the second version had 8.0, 3.2 and 2.6. At double cost 2.70, one hour late 4.01, four hours late 2.97.

**Tried on the way:** about 60 versions, all on data to 2023, which makes about 1,630 with everything before. A covariance matrix for the risk (6 settings) and a trend rule (9) did not help. Neither did symmetric trees (3) or a 72-hour forecast (3). Hourly trading of the old forecast alone did not either. The gain came from adding the 8-hour forecast. Small trees with one seed gave 4.80 and with two 5.12, and trees twice as large about 5.5. The small ones were taken for their speed.

**What would count as good:** a Sharpe of 2.5 from daily profits, above 1.79 at least, and a 95% interval above zero.

**Expectation.** The second version kept 42% of its development Sharpe. The same share here is 2.1, and anything from 1 to 3 would not surprise. It is reported whatever it is, and nothing is changed after it.

## Outcome of the third version (added after it)

January 2024 to 25 December 2026, orders sized at the decision, strict costs: Sharpe **2.62** from daily profits and 2.27 from 28-day profits. 42.5% a year, worst fall 17%.

| Mark | Result | Met? |
|---|---|---|
| Sharpe of 2.5 from daily profits | 2.62 | **Yes** |
| Above the second version's 1.79 | 2.62 | **Yes** |
| 95% interval above zero | 1.48 to 3.79 | **Yes** |

By year 2.60, 3.40 and 2.10. At costs of 6, 8 and 10 basis points 3.29, at double cost 1.98, one hour later 1.98, four hours later 1.09. The C++ engine and the Python accounts agree on every day to within 0.03% of capital.

No setting was changed after this run. The model for live prices was then fitted on all data to 27 December 2026, and its forward test starts after that.

## Another look: Hyperliquid's coins and small accounts (2 January 2027)

A question about real use, not a new version. The third version's forecasts and rules were run on 2024 to 2026 with only the coins Hyperliquid listed, and with its smallest order. This is a further look at those years, with 13 and 3 account sizes, and nothing was chosen from it. The Sharpe falls from 2.62 to 1.66, or to 1.27 when the 100 busiest coins are picked among those listed, and 2026 is close to zero in both. Results: `reports/ml_small_account.csv`. The listing dates and lots in `reports/hyperliquid_coins.csv` come from public funding and candle files that end in July 2026. Of the coins listed later, only those seen in the live test are included, from August 2026.
