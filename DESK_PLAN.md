# A one-person crypto desk with $100

Plan and first evidence, 2 January 2027. Simulated money only. Real orders need a separate decision.

## Where to trade

Delta Exchange India is the best fit found so far. Its futures are margined in rupees, it is registered with India's Financial Intelligence Unit, which is a reporting duty and not a licence, and its public data needs no account. It lists 198 coins at a fee of 0.05% to take and 0.02% to make, plus 18% GST. An order is a whole number of lots, and for 172 of the coins a lot costs under $5.

- **Hyperliquid:** smallest order $10, not registered in India, and lacks the coins where the profit is.
- **Binance:** has every coin and is registered, but I have not confirmed that it offers futures to Indian residents.
- **Spot crypto:** each sale has 1% tax taken at source, which ends any fast strategy and any trade of spot against futures.

Risks: the Enforcement Directorate searched Delta and CoinDCX on 4 and 5 November 2026 over alleged foreign exchange violations. Nothing is proven, and both say they work normally. The tax treatment of crypto futures is not settled. Ask an accountant.

## First evidence

**1. The hourly strategy on Delta: build this.** Forecasts from Binance's data, as frozen in version three. Trades at Delta's own mark price, its own funding, real listing dates, coins it later removed included, whole lots. No setting was chosen here. It is a further look at 2024 to 2026, not a clean test.

| Capital | Cost of a trade | Sharpe | 2024, 2025, 2026 | A year | Worst fall |
|---|---|---|---|---|---|
| $100 | 0.13%, today's fee and spread | 2.62 | 2.53, 2.18, 3.35 | 23% | 5% |
| $100 | 0.20% | 2.31 | 2.18, 1.82, 3.09 | 20% | 6% |
| $100 | 0.30% | 1.86 | 1.68, 1.31, 2.70 | 16% | 7% |
| $100, an hour late | 0.13% | 2.16 | 2.10, 1.34, 3.24 | 18% | 6% |
| $200 | 0.13% | 2.28 | 1.78, 2.59, 2.42 | 21% | 6% |
| $1,000 | 0.13% | 2.54 | 1.56, 3.22, 2.70 | 26% | 7% |

Half the spread is 0.062% today, weighted by what the strategy trades. Spreads in past years are not known. At $100 the result moves with rounding: leaving out coins whose lot is over 5% of capital gives 1.65.

**2. Market making on Binance: no.** 50 coins on 4 days of 2026: a resting order that fills has earned 0.003% on average a minute later, or lost 0.006% when weighted by size. The fee is 0.02%.

**3. Short-horizon signals, trading at once: no.** After the sharpest 15-minute moves, prices come back 0.14% in the next hour. A round trip costs about 0.14% on Binance and 0.24% on Delta.

**4. Funding and basis: no, with $100 in India.** It needs spot, or a second futures venue that is legal here.

**5. Resting orders on Delta: test this next.** Delta's spreads are three to five times Binance's, and a resting order pays 0.024% with GST instead of 0.059%. Binance's price says early when a resting order is about to be hit for a bad reason. This is where a fast engine can earn something: it must cancel before others trade. It needs recorded order books from both, which nobody publishes for Delta.

## Build

1. Recorder for Delta's order books and trades beside a reference price, in C++.
2. Hourly decisions by the existing engine, with Delta's lots, fees and funding.
3. Execution in C++: rest an order near the reference price, cancel when that moves, cross the spread at the end of the hour. Measured against always crossing.
4. Order limits, a check of positions against the exchange every hour, and a stop.
5. Simulated trading on live order books for 14 days.

## What counts as a pass after 14 days

Written before the first day, and not changed after it:

- at least 99% of hourly decisions taken within five minutes;
- average cost of a trade, fee and spread, at most 0.15%;
- total profit within 0.5% of capital of a replay of the same hours;
- no limit broken, and positions that always match;
- never more than 5% below the start.

These show that it runs as designed. They cannot prove the Sharpe: over 14 to 20 days a measured Sharpe is uncertain by about 4 or 5 either way. With $100 the backtest's profit is about $23 a year, so a paid server would cost more than the strategy earns.
