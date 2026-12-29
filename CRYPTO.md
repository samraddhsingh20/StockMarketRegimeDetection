# Crypto futures: research, development and deployment

A long and short portfolio of the 30 most traded crypto perpetual futures. It was researched on 2017 to 2023, tested once on 2024 to 2026, and trades simulated money on live Hyperliquid prices.

## Results, January 2024 to 26 December 2026

After fees, spreads, slippage and funding.

| | Sharpe | Yearly return | Worst fall |
|---|---|---|---|
| Regime-weighted portfolio, the entry that was tested | 0.64 | 8.9% | 20% |
| **Same portfolio with no hidden Markov model** | **1.50** | **25.6%** | **19%** |
| Hold every coin, same risk target | -0.24 | -4.3% | 23% |
| Hold bitcoin | 0.16 | -7.0% | 74% |

**How to read this honestly**

- **The regime model failed.** It was the planned entry, it missed its mark of 1.5, and it did worse than leaving it out: -0.85, 95% interval -1.60 to -0.11.
- **The 1.50 was a comparison in that test, not the entry.** Choosing it is hindsight, and its own 95% interval, -0.13 to 3.14, includes zero.
- **On 50 other coins the simple rule made less:** Sharpe 0.49, interval -0.83 to 1.68. That is weak support, not proof.
- About 1,430 versions have been compared in this repository. Every plan was committed before its test, in [MOMENTUM_PLAN.md](MOMENTUM_PLAN.md).

## Research

| Signal | Idea | Sharpe alone, 2024 to 2026 |
|---|---|---|
| Relative strength | Buy coins high in their 15 to 40 day price range, short coins low in it | 1.57 |
| Carry | Buy coins whose holders are paid funding, short coins whose holders pay a lot | 0.40 |
| Low volatility | Buy calm coins, short wild ones | 0.61 |
| Market regime (HMM) | Hold the whole market in up spells, short it in down spells | 0.18 |

- **What was dropped:** hourly signals. They traded so often that costs took all of the profit.
- **Why the calm or stressed model failed:** in development, relative strength made twice as much for its risk in calm markets as in stressed ones, so the model cut it under stress. After 2023 it did as well in both (1.46 and 1.64). The pattern was chance.
- **Data:** every perpetual future on Binance since 2021, with those that ended, so failed coins count. Sources are in [data/README.md](data/README.md).

## Development

One package, `src/regime_detection/crypto`. The backtest and the live system share the code that sets positions and the code that decides what to trade.

| File | Job |
|---|---|
| `strategy.py` | Universe, signals, HMMs, position sizes and limits |
| `simulate.py` | Backtest: drifting positions, costs by coin size, funding, contracts that end |
| `feed.py` | Live prices, funding and order books, with retries and rate limits |
| `execution.py` | Fills an order level by level in the real order book, and stops at 0.5% slippage |
| `trader.py` | Values the account, checks the data and the risk, trades, saves |

**Checks**

- Trading two days later gives a Sharpe of 1.57, so the result does not hang on speed.
- No day uses later prices: the last row is the same when the future is cut off.
- The live loop, replayed on stored prices, earns what the backtest says.
- A separate implementation from the raw files gave 1.52 against 1.50, with daily returns correlated 0.999.

## Deployment

A GitHub Action runs shortly after midnight UTC. It reads live prices, decides, fills against the real order book and saves the record to the [`crypto-paper-record`](../../tree/crypto-paper-record) branch. It has no keys and cannot place a real order.

**What stops it from doing harm**

- It refuses to trade on old or thin data, or on a target outside the limits (25% in a coin, 200% in total).
- Everything is closed, and the account stops, after a fall of 25% from its peak.
- A second run on the same day changes nothing. A crash cannot leave a half-written account.

**Two accounts run side by side**, with and without the regime model, on the same prices.

## Limits

- Three test years are short, and the intervals are wide.
- At twice the assumed cost the simple version's Sharpe falls from 1.50 to 1.04, and at three times to 0.59. Larger accounts pay more. The live order-book costs will show whether 7 to 15 basis points a trade was right.
- Trading size on one exchange carries the risk that it fails, which no backtest shows.
- The strategy was tested on Binance prices and runs on Hyperliquid, which lists fewer coins.

## Run it

```bash
python scripts/build_crypto.py FUTURES_DIR SPOT_DIR crypto.parquet 2026
python scripts/crypto_develop.py crypto.parquet     # reads 2017 to 2023 only
python scripts/crypto_test.py crypto.parquet        # the test
python scripts/crypto_next50.py crypto.parquet      # 50 other coins
python scripts/crypto_checks.py crypto.parquet      # harsher costs and later trades
python scripts/crypto_paper.py record               # one live step, simulated money
```
