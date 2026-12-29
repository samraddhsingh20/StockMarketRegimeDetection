# Machine learning on crypto futures

A model ranks 100 crypto futures by their next 24 hours. The strategy buys the best, shorts the worst, and has no exposure to the market. It covers research, a test that failed, the repair, a check by a second implementation, and a live version trading simulated money every four hours.

![Profit after costs](reports/ml_growth.png)

| January 2024 to December 2026 | Sharpe after costs | From 28-day profits | A year | Worst fall |
|---|---|---|---|---|
| **Second version, strict costs** | **1.92** | 1.79 | 25.8% | 15% |
| Second version, costs of 6 to 10 basis points | 2.55 | 2.27 | 37.4% | 12% |
| Second version, double the strict costs | 1.33 | 1.18 | 13.5% | 14% |
| Linear model, same inputs and optimiser | -0.05 | -0.07 | -0.2% | 6% |
| First version, the one clean test | 0.39 | 0.37 | 5.3% | 24% |

**Read this before quoting the 1.92.** The first version was tested once on these years and failed. The second was designed after seeing why, with its settings chosen only on data to 2023. So 2024 to 2026 is a second look, not a clean test. The clean test is the live record, which has only just begun.

## How it works

1. **Data.** 15-minute bars of 666 Binance perpetual futures since 2020, including those that have ended, and all funding payments.
2. **Features.** 50 per coin (returns over 1 hour to 30 days, volume, buying pressure, volatility, funding), each also as a rank, and eight for the market.
3. **Model.** Boosted trees forecast the next 24 hours' return after funding, against the other coins. Refitted every three months on earlier data only.
4. **Portfolio.** An optimiser picks the positions with the best expected profit after risk and trading costs. It trades only when a forecast is worth four times the cost of acting on it. Zero net dollars, zero beta, at most 5% in a coin, no borrowing.
5. **Costs.** 7 basis points a trade for the largest five coins, 10 for the next fifteen, 15 for the rest, and all funding.

## What the failed test taught

The first version's forecasts earned 50% of capital a year from prices. Trading costs took 27% and funding 17.5%. It shorted coins whose shorts were paying large funding fees, because its training target never showed them, and it traded a fixed share of the way every time, whether or not a trade could pay. Fixing the target and adding the optimiser cut trading by three quarters. The optimiser made most of the difference: without it the same forecasts have 0.75.

## Why believe it, and why not

- The 95% interval is 0.75 to 3.18, and its lead over the linear model is +0.72 to +3.14.
- All three years made money: 1.59, 2.48 and 1.83. 72% of months did.
- A second implementation gives 1.90. Tests scramble later data and check that no earlier decision changes.
- It weakens with delay (1.32 when four hours late) and with cost (1.33 at double).
- About 1,570 versions have been tried in this repository, some 45 of them on this model and its portfolio. Selection used only data to 2023.
- An exchange failing or closing positions by force is not in the numbers.

## Live version

`scripts/ml_live.py` runs every four hours on Hyperliquid's public prices. It rebuilds the features, forecasts, optimises, and fills simulated orders against the real order book with the exchange's fee. It refuses stale or thin data, checks its limits twice, sells everything after a 25% fall, and records each decision once. It holds no keys and cannot place a real order.

The model learned on Binance and trades on Hyperliquid, which is smaller. A coin is therefore given Binance's usual volume for its rank. The live record is on the branch `ml-paper-record`.

## Run it

```
python scripts/ml_build.py BARS DAILY OUT 2020-01-01 2026-12-27
python scripts/ml_second.py OUT FORECASTS 2024-01-01 2026-12-25 ml_second_look
python scripts/ml_freeze.py OUT
python scripts/ml_live.py RECORD CACHE
```

The plan, the marks and both outcomes are in [ML_PLAN.md](ML_PLAN.md).
