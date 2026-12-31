# Machine learning on crypto futures

A model ranks 100 crypto futures by their next 24 hours. The strategy buys the best, shorts the worst, and has no exposure to the market. It covers research, a test that failed, the repair, a C++ engine that reproduces the research, attempts to break the result, and a live version trading simulated money every four hours.

![Profit after costs](reports/ml_growth.png)

| January 2024 to December 2026 | Sharpe after costs | From 28-day profits | A year | Worst fall |
|---|---|---|---|---|
| **Second version, strict costs** | **1.92** | 1.79 | 25.8% | 15% |
| The same, by the C++ engine with order sizes fixed before the trading hour | 1.79 | 1.65 | 24.1% | 15% |
| Second version, costs of 6 to 10 basis points | 2.55 | 2.27 | 37.4% | 12% |
| Second version, double the strict costs | 1.33 | 1.18 | 13.5% | 14% |
| Linear model, same inputs and optimiser | -0.05 | -0.07 | -0.2% | 6% |
| First version, the one clean test | 0.39 | 0.37 | 5.3% | 24% |

**Read this before quoting the 1.92.** The first version was tested once on these years and failed. The second was designed after seeing why, with its settings chosen only on data to 2023. So 2024 to 2026 is a second look, not a clean test. The clean test is the live record, which has only just begun.

**1.92 or 1.79?** The research code sizes each order at the price it trades at, which is an average over the next hour. The C++ engine can fix the size when the decision is made, from prices already known. That is the stricter reading, and it gives 1.79. When only one number is wanted, use that one.

## How it works

1. **Data.** 15-minute bars of 666 Binance perpetual futures since 2020, including those that have ended, and all funding payments.
2. **Features.** 50 per coin (returns over 1 hour to 30 days, volume, buying pressure, volatility, funding), each also as a rank, and eight for the market.
3. **Model.** Boosted trees forecast the next 24 hours' return after funding, against the other coins. Refitted every three months on earlier data only.
4. **Portfolio.** An optimiser picks the positions with the best expected profit after risk and trading costs. It trades only when a forecast is worth four times the cost of acting on it. Zero net dollars, zero beta, at most 5% in a coin, no borrowing.
5. **Costs.** 7 basis points a trade for the largest five coins, 10 for the next fifteen, 15 for the rest, and all funding.

## What the failed test taught

The first version's forecasts earned 50% of capital a year from prices. Trading costs took 27% and funding 17.5%. It shorted coins whose shorts were paying large funding fees, because its training target never showed them, and it traded a fixed share of the way every time, whether or not a trade could pay. Fixing the target and adding the optimiser cut trading by three quarters. The optimiser made most of the difference: without it the same forecasts have 0.75.

## The C++ engine

`cpp/` holds a C++20 engine with no dependencies. It takes one hourly bar at a time, so it has no later data to look at. It keeps rolling windows for every coin, computes the model's 108 inputs, reads the LightGBM model from its text file, evaluates the trees and solves for the positions.

- **It agrees with the research code.** On all 6,540 decisions from January 2024 to December 2026, 2 of 69 million inputs differ by more than 0.001%. The largest gap in a forecast is 0.00000007.
- **It gives the same profit.** Trading by itself from raw hourly bars, with the models refitted each quarter, it has a Sharpe of 1.915 with the research sizing, against 1.916. The two paths differ slightly because the optimiser stops once it is within 0.1% of neutral, and the last digit can decide whether it takes one more step.
- **It is fast.** From a finished bar to new positions takes about 2 milliseconds for 600 coins on one core. The Python live program needs about 2 seconds, because it rebuilds every table. Replaying seven years of hourly bars for 666 coins, with 6,540 decisions, takes 27 seconds.
- **It is tested.** Rolling medians and ranks against plain sorting, damaged model files, no memory allocated while running, and accounts that add up. CI builds it with g++ and clang++, with the address and undefined-behaviour sanitizers on.
- **It watches the live version.** At every live decision it takes the same decision from the same bars. The gap is recorded in `engine.csv`. It never trades.

## Trying to break it

`scripts/ml_stress.py` changes nothing about the strategy. It only asks how it could be wrong. It uses the research run, the one with 1.92.

| Question | Answer |
|---|---|
| Is it a known effect? | Partly. Momentum, reversal, funding, volatility, size and the market explain 21.5% of its daily swings. What is left earns 18.4% a year after costs (t = 2.6). |
| Does the forecast work, before any portfolio? | Its rank correlation with the outcome is 0.050 on average (t = 10.1), above zero on 64% of days. |
| Would noise have done as well? | No. With labels shuffled between the coins of each hour and everything retrained, five times, the Sharpe after costs is -2.46 to -1.06. Before costs it averages -0.07. |
| Could it be luck? | Best of 13 worthless strategies on these years: 0.99 expected. The chance that the true Sharpe is higher than that is 94%. If all 1,570 versions had been picked on these years, luck alone would give 1.96, more than this result. They were not, but only the live record can settle it. |
| How much money can it run? | About $10 million. With a square-root law of market impact on top of the strict costs, the Sharpe is 1.57 at $1 million, 1.32 at $3 million, 0.83 at $10 million and nothing at $30 million. The optimiser is not told about impact. |

## Why believe it, and why not

- The 95% interval is 0.75 to 3.18, and its lead over the linear model is +0.72 to +3.14.
- All three years made money: 1.59, 2.48 and 1.83. 72% of months did.
- A second implementation gives 1.90. Tests scramble later data and check that no earlier decision changes.
- It weakens with delay (1.32 when four hours late) and with cost (1.33 at double).
- About 1,570 versions have been tried in this repository, some 45 of them on this model and its portfolio. Selection used only data to 2023.
- Its largest known tilt is towards calm coins and past winners. A sharp turn in either would hurt.
- An exchange failing or closing positions by force is not in the numbers.

## Live version

`scripts/ml_live.py` runs every four hours on Hyperliquid's public prices. It rebuilds the features, forecasts, optimises, and fills simulated orders against the real order book with the exchange's fee. It refuses stale or thin data, checks its limits twice, sells everything after a 25% fall, and records each decision once. It holds no keys and cannot place a real order.

The model learned on Binance and trades on Hyperliquid, which is smaller. A coin is therefore given Binance's usual volume for its rank. The live record is on the branch `ml-paper-record`.

## Run it

```
python scripts/ml_build.py BARS DAILY OUT 2020-01-01 2026-12-27
python scripts/ml_second.py OUT FORECASTS 2024-01-01 2026-12-25 ml_second_look
python scripts/ml_engine.py OUT MODELS FORECASTS
python scripts/ml_stress.py OUT FORECASTS
python scripts/ml_freeze.py OUT
python scripts/ml_live.py RECORD CACHE
```

The engine alone, with its test and its timing:

```
cmake -S cpp -B cpp/build && cmake --build cpp/build -j 4
cpp/build/engine_test models && cpp/build/engine_bench models
```

The plan, the marks and both outcomes are in [ML_PLAN.md](ML_PLAN.md).
