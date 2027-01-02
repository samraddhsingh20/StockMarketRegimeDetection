# Machine learning on crypto futures

A model forecasts 100 crypto futures against each other every hour. The strategy buys the best, shorts the worst, and has no exposure to the market. The project covers research, a test that failed, two repairs, a C++ engine that decides in microseconds, attempts to break the result, and live versions trading simulated money.

![Profit after costs](reports/ml_growth.png)

| January 2024 to December 2026, after costs | Sharpe | From 28-day profits | A year | Worst fall |
|---|---|---|---|---|
| **Third version, every hour, strict costs** | **2.62** | 2.27 | 42.5% | 17% |
| Third version, costs of 6 to 10 basis points | 3.29 | 2.74 | 57.0% | 17% |
| Third version, double the strict costs | 1.98 | 1.70 | 26.5% | 15% |
| Second version, every four hours, strict costs | 1.79 | 1.65 | 24.1% | 15% |
| Linear model, second version's inputs and optimiser | -0.05 | -0.07 | -0.2% | 6% |
| First version, the one clean test | 0.39 | 0.37 | 5.3% | 24% |

**Read this before quoting the 2.62.** The first version was tested once on these years and failed. The second and third were designed after seeing that, with every setting chosen on data to 2023 and written down in [ML_PLAN.md](ML_PLAN.md) before the run. So 2024 to 2026 is a third look, not a clean test. The clean test is the live record, which has only just begun.

**2.62 or 2.45?** Orders are filled at the average of the next hour's open, high, low and close. Filled evenly over the four quarters of that hour instead, the Sharpe is 2.45. "About 2.5" is a fair summary.

## How it works

1. **Data.** 15-minute bars of 669 Binance perpetual futures since 2020, including those that have ended, and all funding payments.
2. **Features.** 50 per coin (returns over 1 hour to 30 days, volume, buying pressure, volatility, funding) and eight for the market.
3. **Model.** Boosted trees forecast the next 8 and the next 24 hours' return after funding, against the other coins. 1,200 small trees in all. Refitted every three months on earlier data only.
4. **Portfolio.** An optimiser picks the positions with the best expected profit after risk and trading costs. It trades only when a forecast is worth four times the cost of acting on it. Zero net dollars, zero beta, at most 5% in a coin, no borrowing. Order sizes are fixed at the decision, from prices already known.
5. **Costs.** 7 basis points a trade for the largest five coins, 10 for the next fifteen, 15 for the rest, and all funding.

## What the failed test taught

The first version's forecasts earned 50% of capital a year from prices. Trading costs took 27% and funding 17.5%. It shorted coins whose shorts were paying large funding fees, because its training target never showed them, and it traded a fixed share of the way every time, whether or not a trade could pay. Fixing the target and adding the optimiser cut trading by three quarters. The optimiser made most of the difference: without it the same forecasts have 0.75.

## What the third version changed

- **Decisions every hour, and a second forecast.** Trading the 24-hour forecast more often did not help. Adding an 8-hour forecast did. It lifted the Sharpe on data to 2023 from 4.28 to 5.12, and the later years held up better.
- **Fewer inputs and smaller trees.** The 50 rank inputs could go without a loss. Trees of four levels lose a little against larger ones, and they are what makes the engine fast.
- **One code path.** The engine that trades also makes the training data, so a model cannot see inputs computed in two different ways.

About 60 variations were tried on the way, all on data to 2023. What did not help is listed in [ML_PLAN.md](ML_PLAN.md).

## The C++ engine

`cpp/` holds a C++20 engine with no dependencies. It takes one hourly bar at a time, so it has no later data to look at.

**A full decision takes about 34 microseconds**, where the first engine needs 2,400. The clock starts when the finished hourly bars of 600 coins are in memory and stops when the new positions are. Between the two are the ranking of all coins, 58 inputs for each of the 100 that are traded, 1,200 trees and the optimiser. Receiving data and sending orders are not included. All times are medians on one core, and CI measures them again on every push.

| Microseconds | Intel Sapphire Rapids, 2.1 GHz | AMD EPYC 9V74 (GitHub) | AMD EPYC 7763 (GitHub), no AVX-512 |
|---|---|---|---|
| Inputs | 10 | 7 | 28 |
| Trees | 18 | 18 | 206 |
| Optimiser | 4 | 8 | 5 |
| **Bar to positions** | **34** | **33** | **245** |
| First engine, 108 inputs and 600 larger trees | 2,400 | 1,900 | 1,980 |

How it gets there:

- **Work is moved out of the way.** After the orders are out, the engine spends 0.9 milliseconds adding up every window except its next hour. When the bar arrives, only that hour is missing.
- **Trees without branches.** Each distinct question (is this input at most this value?) is asked once for all coins, and the answer is a mask with one bit a coin. A tree is then eleven bit selections and a table lookup, whatever the inputs are.
- **Everything in columns**, so that one instruction handles 8 to 64 coins, with a logarithm written for that.
- **Rehearsals.** While waiting, the engine answers made-up bars, so that the real one finds code and data in the processor's caches. Without them a decision takes about 43 microseconds.

How it is checked:

- **Against the first engine and the research code.** Every input in every hour, with missing bars and coins that come and go. The first engine itself was compared with the research code on all 6,540 decisions from January 2024 to December 2026, 2 of 69 million inputs differ by more than 0.001%.
- **Against a second set of accounts.** Python walks LightGBM's own trees, solves for the positions and keeps the books. Over three years the daily profits differ by at most 0.03% of capital, because the engine rounds leaves to 16 bits.
- **By CI** with g++ and clang++, with the address and undefined-behaviour sanitizers, and with and without vector instructions, which must agree to the last bit. No memory is allocated while it decides.

Replaying seven years of hourly bars for 669 coins, with 26,160 decisions, takes 50 seconds.

## Trying to break it

`scripts/ml_hourly_stress.py` changes nothing about the strategy. It only asks how it could be wrong.

| Question | Answer |
|---|---|
| Does it need to trade at once? | It needs to be quick. Filled in the first 15 minutes 2.70, in the last 45 minutes of the hour 2.35, in the last 15 minutes 2.23. A decision one hour late gives 1.98, four hours late 1.09. |
| Is it a known effect? | Partly. Momentum, reversal, funding, volatility, size and the market explain 18% of its daily swings. What is left earns 36.3% a year after costs (t = 4.2). |
| Does the forecast work, before any portfolio? | Its rank correlation with the outcome is 0.042 over 8 hours and 0.043 over 24, with t-values of 13 and 10. |
| Would noise have done as well? | No. With shuffled labels and two full retrainings, the Sharpe after costs is -5.61 and -3.95. Before costs it is -0.98 and 0.02. |
| Could it be luck? | Best of 14 worthless strategies on these years: 1.01 expected. The chance that the true Sharpe is higher than that is 99.7%. If all 1,630 versions had been picked on these years, luck alone would give 1.96, and the chance falls to 87%. |
| How much money can it run? | A few million dollars. With a square-root law of market impact on top of the strict costs, the Sharpe is 1.99 at $1 million, 1.52 at $3 million, 0.61 at $10 million and below zero at $30 million. The optimiser is not told about impact. The second version trades a third as much and carries more: 0.83 at $10 million. |

## On an exchange with fewer coins, and on a small account

The result above trades every coin on Binance. The live tests run on Hyperliquid, which lists fewer. `ml_small_account.py` repeats the same years with the coins that were listed there at each hour, whole lots, and no order under $10. Prices and funding are still Binance's. It was run after the result was known and nothing was chosen from it.

| January 2024 to December 2026, after costs | Sharpe | A year | Worst fall | 2024, 2025, 2026 |
|---|---|---|---|---|
| All of Binance's coins, as above | 2.62 | 42.5% | 17% | 2.61, 3.40, 2.10 |
| Those of them that Hyperliquid lists, 75 on average | 1.66 | 16.5% | 6% | 2.03, 2.53, 0.16 |
| The same with $1,000 | 1.48 | 15.4% | 6% | 1.83, 2.04, 0.34 |
| Hyperliquid's own 100 busiest, as the live program picks them | 1.27 | 15.5% | 10% | 2.29, 1.75, -0.16 |
| The same with $1,000 | 0.98 | 12.9% | 13% | 1.69, 1.54, -0.24 |

**A large part of the profit comes from coins that only Binance lists, and on Hyperliquid's coins 2026 made almost nothing.** An account of $100 cannot trade at all: the largest position is 5%, which is $5, and the smallest order is $10. From about $2,000 the smallest order hardly matters.

## Why believe it, and why not

- The 95% interval is 1.48 to 3.79.
- All three years made money: 2.60, 3.40 and 2.10. 83% of months did.
- The settings, the marks and the expectation (about 2.1) were committed before the run.
- It is a third look at the same years. The second version's result on them was known when this one was designed.
- Funding costs 13.5% of capital a year, trading 16.6%. Both are already taken off.
- About 1,630 versions have been tried in this repository, some 100 of them on this model and its portfolio. Selection used only data to 2023.
- An exchange failing or closing positions by force is not in the numbers.

The same questions for the second version are in `scripts/ml_stress.py` and `reports/ml_stress.json`.

## Live versions

Both run on Hyperliquid's public prices, with simulated money. Neither holds keys, and neither can place a real order. The record is on the branch `ml-paper-record`.

- **Second version**, `scripts/ml_live.py`: every four hours it fills simulated orders against the real order book with the exchange's fee. It refuses stale or thin data, checks its limits twice, sells everything after a 25% fall, and records each decision once. The C++ engine takes the same decision beside it and the gap is recorded.
- **Third version**, `scripts/ml_hourly_live.py`: a forward test from 31 December 2026, 12:00 UTC, with a model frozen before that. It wakes every few hours and takes the decisions of the hours since, each from the bars that had ended by then, at the backtest's fills and costs. Real hourly trading would need a machine that is always on.

The models learned on Binance and trade on Hyperliquid, which is smaller. A coin is therefore given Binance's usual volume for its rank.

## Run it

```
python scripts/ml_build.py BARS DAILY OUT 2020-01-01 2026-12-27
python scripts/ml_second.py OUT FORECASTS 2024-01-01 2026-12-25 ml_second_look
python scripts/ml_engine.py OUT MODELS FORECASTS
python scripts/ml_stress.py OUT FORECASTS
python scripts/ml_freeze.py OUT
python scripts/ml_live.py RECORD CACHE
python scripts/ml_hourly.py OUT HOURLY_MODELS 2024-01-01 2026-12-25 ml_hourly
python scripts/ml_hourly_stress.py BARS OUT HOURLY_MODELS
python scripts/ml_hourly_freeze.py OUT
```

The engine alone, with its test and its timing:

```
cmake -S cpp -B cpp/build -DNATIVE=ON && cmake --build cpp/build -j 4
cpp/build/engine_test models && cpp/build/engine_bench models
```

The plans, the marks and all three outcomes are in [ML_PLAN.md](ML_PLAN.md).
