# Stock Market Regime Detection

Hidden Markov models for markets, tested on data they never saw. The main strategy finds hidden **up and down spells** in 68 futures
markets (shares, bonds, currencies, metals, energy and farm goods), and combines them with **carry**, the return a futures position earns if prices stay put.

A newer project here trades crypto futures with **boosted trees** and a cost-aware optimiser, from research to a C++ engine and live paper trading: see [CRYPTO_ML.md](CRYPTO_ML.md).

**After trading costs, 2000 to March 2024, planned in advance and tested once:**

| | Sharpe | 95% interval | Worst fall at 10% volatility |
|---|---|---|---|
| **Regimes + carry** | **1.05** | 0.63 to 1.49 | 17% |
| Simple trend rule, same markets and costs | 0.82 | 0.38 to 1.26 | 20% |
| Buy and hold all 68 markets, equal risk | 0.68 | 0.20 to 1.17 | 29% |
| Buy and hold S&P 500 futures | 0.35 | 0.00 to 0.72 | 37% |

- **It makes money after costs**, and beats holding the S&P 500: +0.70 Sharpe, 95% interval +0.10 to +1.27.
- **Its lead over the simple trend rule is 1.29x and not quite significant:** +0.23, interval -0.02 to +0.50.
- **The HMM's own part is not proven.** The simple trend rule plus carry got 0.95. The HMM's lead over that is 0.10, interval -0.10 to +0.31.

![Growth of $1](reports/futures_growth.png)

## Regimes as a trading signal

**How it works.** Each market is assumed to be in a hidden up or down spell. One Gaussian HMM, shared by all markets, is fitted by Baum-Welch on returns measured in units of each
market's volatility, using earlier data only and refitted every five years. The forward filter then gives each day's probability of an up spell, and the position follows it: long
when up is likely, short when down is. The model learned spells of about 300 to 420 days. Carry gets equal weight. Risk is split equally between
the six classes, then between the markets in each. Decisions made at one close are traded at the next.

**Costs.** Every trade pays twice the cost quoted in the data plus commission, and at least 3% of a usual day's move. Switches between contracts and volatility rebalancing are charged too.

| Cost level | Regimes + carry | Simple trend rule |
|---|---|---|
| None | 1.21 | 1.07 |
| Quoted cost | 1.13 | 0.94 |
| **Twice quoted, set in advance** | **1.05** | **0.82** |
| 4 times quoted | 0.89 | 0.57 |
| 8 times quoted | 0.58 | 0.07 |

**By period**

| | 2000-2009 | 2010-2019 | 2020 to March 2024 |
|---|---|---|---|
| Regimes + carry | 1.37 | 0.89 | 0.54 |
| Simple trend rule | 1.06 | 0.59 | 0.64 |
| Buy and hold S&P 500 futures | -0.09 | 0.86 | 0.62 |

**Checked afterwards** ([reports/futures_checks.csv](reports/futures_checks.csv))

- Trading ten days later still gives 0.99. Leaving out any one class gives at least 0.82, and leaving out 2008 gives 1.03.
- At 10% volatility it earned 10.5% a year above cash, and lost money in 4 of 24 full years.
- It was up in 8 of the S&P 500's 10 worst quarters. Its correlation with the S&P 500 is -0.12.
- A second implementation, written separately, gives a Sharpe of 1.05 and almost identical daily returns.

**How it was tested.** 62 versions were compared on data up to 1999 ([reports/futures_versions.csv](reports/futures_versions.csv)). The version, costs, benchmarks and pass marks
were then [committed](MOMENTUM_PLAN.md) before any strategy return after 1999 was computed. 802 versions were compared in all studies in this repository.

**Limits**

- **The ideas are not new.** [Trend following](https://ideas.repec.org/a/eee/jfinec/v104y2012i2p228-250.html) and [carry](https://www.nber.org/papers/w19325) are published, and were known to have worked over much of this period.
  So the choice of ideas was not blind, even though the rule was fixed before the test.
- It has been weaker lately: 0.54 since 2020, below the simple trend rule. Carry lost money in those years.
- **The lead over the S&P 500 comes from 2000 to 2009.** Since January 2010 they are level, 0.77 against 0.76.
- The stricter interval for a seventh test includes zero for both leads: -0.12 to +1.53 against the S&P 500, -0.11 to +0.59 against trend.
- 68 markets in whole contracts need a large account. Rounding to whole contracts, margin and market impact are not modelled.
- The list of markets comes from one trader's files today, so delisted markets may be missing.

## Crypto futures: research to paper trading (rounds 10 and 11)

A long and short portfolio of the 30 most traded crypto futures, taken from research to simulated trading on live prices. Full write-up: **[CRYPTO.md](CRYPTO.md)**.

- The regime-weighted entry **missed its mark**: Sharpe 0.64 after costs, January 2024 to December 2026.
- The same portfolio with no HMM got 1.50, but it was a comparison there and not the entry. On 50 other coins it got 0.49.
- Both now trade simulated money on live prices, side by side.

## Hedged funding income (round 9)

**The trade.** Buyers of crypto perpetual futures often pay sellers a "funding" fee. Buying the coin and shorting the same amount of its perpetual earns the fee with almost no price risk.
The fee is high in some spells and below the return on cash in others. A two-state HMM on market-wide funding decides when to be in, and each coin's own two-week average decides what to hold.

**Tested once, January 2024 to September 2026, after costs and above cash.** The rule and pass marks were committed first, in [MOMENTUM_PLAN.md](MOMENTUM_PLAN.md).

| | Sharpe | Sharpe at double cost | Yearly return above cash |
|---|---|---|---|
| **Regimes + coin funding** | **2.45** | 0.54 | 1.2% |
| Same rule without the HMM | 0.58 | -0.53 | 0.6% |
| Hedged position held all the time | -5.50 | -7.05 | -5.8% |

- **It passes the target of 1.5, but on thin evidence.** The 95% interval is -0.76 to 4.83, which includes zero.
- **One spell made the profit.** It held positions on 12% of days. Without its best 60 days in a row it made nothing, and it has held nothing since January 2025.
- **The HMM's lead is large but not proven:** +1.86, interval -0.45 to +3.15. It helped by staying out when funding no longer paid.
- **The Sharpe is not comparable with the futures strategy's 1.05.** The real risk here is an exchange failing or freezing, and that is not in the prices.
- **A daily Sharpe flatters this trade.** Funding income is smooth from one day to the next. From 28-day profits the 2.45 is 0.74.

## Funding gaps between two exchanges (round 12)

The aim was a crypto strategy driven by an HMM with a Sharpe above 2 after costs. It short sells a coin on whichever of Binance and Hyperliquid pays the higher funding fee and buys it on the other. An HMM fitted by Baum-Welch forecasts how long each gap lasts. It failed its single test, January 2024 to July 2026.

| Rule | Sharpe, daily profits | Sharpe, 28-day profits | Return above cash, a year |
|---|---|---|---|
| HMM and average | 1.40 | 0.56 | 1.2% |
| Same rule, no HMM | 2.16 | 0.85 | 1.9% |

Gaps between the exchanges shrank after 2023. All of the profit came in 2024, and 2025 and 2026 lost money. Plan, marks and outcome are in [MOMENTUM_PLAN.md](MOMENTUM_PLAN.md).

# Earlier strategies

The strategies below came first and are kept as they were. The repository before the futures strategy is at commit [b161ae1](https://github.com/samraddhsingh20/StockMarketRegimeDetection/tree/b161ae1).

A Gaussian HMM also labels each trading day as calm or stressed, and a strategy holds SPY in calm regimes and Treasury bills in stressed ones. Another
uses regimes to size the **momentum factor**: buy past winners, short past losers, and hold less when the model expects a momentum crash.

| Strategy | Data | Sharpe | Benchmark | Ratio | Difference, 95% interval |
|---|---|---|---|---|---|
| **Momentum by regime**, before the cost of trading each share | Shares in six emerging markets, 1998 to 2026, tested once | 1.11 | 0.63, same factor unmanaged | **1.75x** | +0.28 to +0.67 |
| **Same version, after all costs** | 27 commodity futures, 1975 to March 2024, tested once | 0.52 | 0.40, same factor unmanaged | 1.30x | +0.01 to +0.23 |
| SPY or T-bills by regime, after costs | SPY, 2000 to September 2026 | 0.50 | 0.41, buy and hold | 1.22x | -0.26 to +0.43 |

The momentum gain is statistically significant, but it is a research result: at typical emerging-market trading costs neither momentum
portfolio makes money as tested ([details](#what-real-trading-costs-do)). Commodity futures are cheap to trade, and
there the gain survives all costs but is smaller, and only just significant. The SPY gain is not significant, although maximum drawdown fell from 55% to 17%.

![Momentum by regime](reports/momentum_growth.png)

## Regimes and momentum crashes

Momentum earns well for years and then loses badly when a falling, volatile market rebounds, as in 2009. Those are the conditions an HMM can
recognise. **The idea is not new.** [Barroso and Santa-Clara (2015)](https://ciencia.ucp.pt/en/publications/momentum-has-its-moments/) scaled momentum by its recent
volatility and nearly doubled its Sharpe ratio. [Daniel and Moskowitz (2016)](https://www.nber.org/papers/w20439) sized it by forecast mean and variance and
roughly doubled it. [Daniel, Jagannathan and Kim](https://www.nber.org/papers/w18169) predicted its crashes with a hidden Markov model. What is added here is
a test, planned in advance, on countries the model never saw.

Four HMMs learn regimes from US momentum since 1926. For each regime they record the average momentum return and variance two days later. Each
day, filtered probabilities give a forecast, and exposure is forecast mean over forecast variance, between 0 and 1.5. The model never sees the test
countries. [MOMENTUM_PLAN.md](MOMENTUM_PLAN.md) fixed each test and its pass marks in a commit before the data was used.

**Every single-shot test in this repository, in order.** 740 versions were compared on development data to reach the version in the three rows before the last.

| Test | Result | Pass? |
|---|---|---|
| Stock, bond and gold allocation, 2013 on | 0.42x | No |
| Stock market timing, 20 countries, to April 2020 | 1.37x, not significant | No |
| Momentum in Europe, Japan and Asia Pacific, 1991 to 2025 | 1.497x, significant | Narrowly missed 1.5 |
| Same model, slower trading: momentum across 24 indices and 23 currencies | +0.19 Sharpe, not quite significant | No |
| Same version again: momentum in shares of six emerging markets | **1.75x** before share trading costs, significant | **Yes**, before those costs |
| Same version again: momentum in 27 commodity futures, all costs included | 1.30x, just significant | No, below 1.5 |
| New strategy: regimes + carry on 68 futures markets, after costs | Sharpe 1.05. Beats the S&P 500 significantly, the trend rule not quite | Two of four marks |

**The emerging markets test in detail**

- The 95% interval of the ratio itself is wide, 1.30x to 4.96x. 80% of bootstrap draws reach 1.5x.
- The difference stays significant if its p-value is multiplied by 740, once for every version ever tried (p = 0.003).
- The Sharpe difference is +0.48. Its 99% interval, stricter because this was the fifth test, is +0.21 to +0.75.
- Simple volatility scaling got 1.33x. The HMM beat it by 0.27 (95% interval +0.12 to +0.43).
- All six countries improved: India, Taiwan, Indonesia, Poland, Brazil and Saudi Arabia.
- Checked afterwards ([reports/momentum_checks.csv](reports/momentum_checks.csv)): 1.68x without the 37 days of 1998, when only
  Brazil had data; 1.42x without 2008-2009, 1.68x at twice the cost, 1.67x with signals used ten
  days late, and at least 1.56x with any one country left out.
- Sliding the exposures to other dates never did as well, in 180 slides.

**Is the HMM needed?** Not clearly. After the test, five more rules without an HMM were run with the same smoothing
([reports/momentum_simple_rules.csv](reports/momentum_simple_rules.csv)). Holding momentum only when the market's 200-day trend is up, scaled by
volatility, got **1.70x**. The HMM's lead over that rule is 0.03, with a 95% interval of -0.19 to +0.25. The rule had looked poor in development (0.76x), and
got 1.04x in Europe, Japan and Asia Pacific, where the HMM got 1.497x. So the HMM was steadier across tests, but on these six countries a
simple rule nearly matched it.

Simple versions of two published rules got 1.31x (six-month volatility, after Barroso and Santa-Clara) and 1.52x (out of the market when it is falling and
volatile, after Daniel and Moskowitz). The HMM's lead over the second is not significant.

### What real trading costs do

The 1.75x charges 20 bps for changing exposure, but nothing for trading the shares inside the factor or for borrowing the ones sold short.
`scripts/momentum_costs.py` charges both sides for every trade. Sharpe ratios:

| Cost per trade | Borrowing cost a year | HMM, re-formed daily as tested | Unmanaged | HMM, trades spread over 21 days | Unmanaged |
|---|---|---|---|---|---|
| 0 | 0 | 1.15 | 0.63 | 1.11 | 0.57 |
| 10 bps | 0 | 0.64 | 0.20 | 0.92 | 0.42 |
| 10 bps | 2% | 0.46 | 0.04 | 0.73 | 0.25 |
| 20 bps | 2% | -0.05 | -0.40 | 0.53 | 0.10 |
| 30 bps | 5% | -0.83 | -1.08 | 0.06 | -0.30 |
| 50 bps | 0 | -1.41 | -1.54 | 0.13 | -0.19 |

- **Where the profit ends.** As tested, the HMM portfolio earns nothing at 22 bps per trade, or 14 bps with 5% borrowing. With trades spread over 21 days,
  those limits are 56 and 33 bps.
- **Real costs are higher.** A [survey for July 2007 to June 2008](https://www.institutionalinvestor.com/article/2btfkd1a923af7kr3nmdc/home/the-cost-of-executing-trades-in-47-countries)
  put average costs at 32 to 60 bps in five of the six countries (it has none for Saudi Arabia). At 50 bps, only the slower version stays above zero, and
  only if borrowing is free.
- **The comparison survives, the profit does not.** The HMM's lead over unmanaged momentum stays significant at every cost level tested for it. The ratio never falls below
  1.5x, but only because the benchmark reaches zero first, so it should not be quoted after costs.
- Against the trend and volatility rule, the HMM has no lead after costs, because it trades more.

### The last test: commodity futures, with every cost included

Because of those costs, one more test was planned where trading is cheap and shorting needs no borrowing. The unchanged version, still trained on US shares only,
sized momentum across 27 commodity futures. Both sides pay 5 bps on every trade, including two trades for each switch of contract.

| Cost per trade | HMM | Unmanaged | Difference, 95% interval |
|---|---|---|---|
| 0 | 0.66 | 0.53 | +0.02 to +0.24 |
| **5 bps, set in advance** | **0.52** | **0.40** | **+0.01 to +0.23** |
| 10 bps | 0.37 | 0.27 | -0.01 to +0.21 |
| 20 bps | 0.09 | 0.00 | -0.03 to +0.19 |

- The ratio is **1.30x, below the 1.5 mark**. The gain is only just significant: the stricter interval for a sixth test, -0.03 to +0.26, includes zero.
- The HMM had the highest Sharpe of the seven rules tried, but its lead over trend plus volatility scaling (0.50) is 0.02 and not significant.
- From 2010 both did worse, at 0.29 against 0.10. The trend plus volatility rule got 0.40, so it was ahead of the HMM in recent years. These periods were
  looked at after the test, so they are descriptive only.
- Scaled to 10% volatility, the worst drawdown was 42% against 47%, so regimes did not remove large losses here.

**Limits**

- The benchmark is momentum without risk management, not the stock market.
- Shorting was hard or forbidden in several of these countries. With real trading costs as well, this is a test of an idea and not a
  strategy anyone could have run for profit.
- Files for Taiwan, Indonesia and Saudi Arabia mostly hold companies that still existed at the end.
- In the US from 1990 the first version got only 1.24x, and volatility scaling did better (1.51x).
- In Europe, Japan and Asia Pacific the HMM's edge over volatility scaling was not significant.

# Timing the stock market

**Result, 2000 to September 2026, after costs:** a Sharpe ratio of 0.50 against 0.41 for buy and hold
(1.22x), with a maximum drawdown of 17% against 55%. The Sharpe gain is not statistically
significant, and in the 2024-2026 holdout the strategy did worse than buy and hold.

![Growth and drawdown](reports/wealth_drawdown.png)

## Results

| Period | Strategy Sharpe | Buy and hold | Ratio | 95% interval for the difference |
|---|---|---|---|---|
| Full walk-forward, 2000 to Sep 2026 | 0.50 | 0.41 | 1.22x | -0.26 to +0.43 |
| 2018 to 2023 | 0.63 | 0.56 | 1.12x | -0.71 to +0.79 |
| Holdout, 2024 to Sep 2026 | 0.72 | 1.02 | 0.70x | -1.15 to +0.43 |

Sharpe ratios use returns in excess of T-bills. Costs are 5 bps per unit of turnover. Intervals come
from a paired stationary bootstrap. The plan in [PROTOCOL.md](PROTOCOL.md) was committed before the
test was run. [MEASUREMENTS.md](MEASUREMENTS.md) shows how each number on this page was measured.

**What the model does.** It finds volatility, not direction. On days the strategy was invested, SPY
returned 10.0% a year with 12% volatility. On days it was out, SPY returned 9.6% with 27%
volatility. Skipping the second group cuts risk a lot and gives up return in proportion to time out
of the market: buy and hold still ended with more money ($8.50 against $5.19 per $1).

**Simple rules get close.** A 200-day moving average rule scored 0.48 over the full period, so the
HMM adds little beyond a one-line trend filter by this measure.

![Sensitivity](reports/sensitivity.png)

Every variant that was run is shown. The holdout figures are in
[reports/sensitivity.csv](reports/sensitivity.csv).

## Does it work on markets it has never seen?

One HMM learned regimes from US history back to 1926, and was applied to 20
other countries' stock markets. [INTERNATIONAL_PLAN.md](INTERNATIONAL_PLAN.md) fixed the benchmark and pass marks
first. 28 versions were compared on US data to 1995, and the chosen one was run once on the countries.

| Sharpe ratio, 1998 to April 2020, after costs | Value | Relative to buy and hold |
|---|---|---|
| HMM strategy, equal-weight pool of 20 countries | 0.35 | **1.37x** |
| Best rule without an HMM (200-day trend) | 0.33 | 1.31x |
| Buy and hold, same 20 countries | 0.26 | 1.00x |

- The strategy had the higher Sharpe in 13 of 20 countries, and a maximum drawdown of 35% against 62%.
- The 95% interval of the Sharpe difference is -0.20 to +0.40, so the gain is **not statistically
  significant**. It is also about the same as the simple trend rule's.
- The data file ends on 1 April 2020, just after a crash, which flatters any strategy that steps aside. Stopping in
  December 2019 instead, the ratio is 1.15x, and 1.14x for the trend rule. This was checked after the test.
- On the US market from 1996 to October 2026, data that earlier studies here had already used, the same
  model scored 0.64 against 0.50 (1.29x).
- On the US development years, 1936-1995, it was no better than buy and hold (1.00x).

The model is now frozen, and its daily signals are recorded in [paper/](paper/README.md) as a
forward test. No money is traded.

## Can a better design reach twice the Sharpe?

A second study let the HMM steer a stock, bond and gold portfolio. [RESEARCH_PLAN.md](RESEARCH_PLAN.md) set
the periods and the selection rule first. 408 versions were compared on 1998-2012 only, and the chosen
one was then run once on 2013 to September 2026.

| Sharpe ratio | 1998-2012 (used to choose) | 2013 on (final test) |
|---|---|---|
| Chosen HMM allocation | 0.95 | **0.34** |
| Same portfolio engine without the HMM | 0.94 | 0.51 |
| Equal-weight stocks, bonds and gold | 0.66 | 0.73 |
| SPY buy and hold | 0.19 | 0.81 |
| Chosen version relative to SPY | 5.01x | **0.42x** |

**It did not.** The 5x in the development period did not carry over. The chosen version held mostly bonds,
which did well before 2013 and badly after 2020. The no-HMM engine matched it in development and beat it
in the final test, so the regime model added nothing here. Over 1998-2026, simply holding equal
weights has 1.55x the Sharpe of SPY with no model at all, so a lift over SPY alone says little about
an HMM.

## Correction to the first version

The first version of this repository fitted one model on 2000-2017 and then called
`GaussianHMM.predict` on the whole 2018-2023 window. That runs the Viterbi algorithm, which chooses
the best state path given *all* the observations, so a label in 2019 depended on data up to 2023.
Shifting labels by a day does not remove this.

| State inference, all else unchanged | Strategy Sharpe | Buy and hold | Ratio |
|---|---|---|---|
| Viterbi on the whole window (original) | 1.01 | 0.55 | 1.85x |
| Filtered probabilities (causal) | 0.68 | 0.55 | 1.23x |

The two methods disagree on 62 of 1,509 days, and those days account for nearly all of the lost
performance. `python scripts/audit_original.py` reproduces the table. These use the original's
Sharpe ratio, with no cash rate, so they differ slightly from the results above.

## How it works

1. **Features** (`data.py`): daily log return and 14-day realised volatility.
2. **Fitting** (`hmm.py`): two-state Gaussian HMM by Baum-Welch, best of five restarts, states ordered
   by return variance so that 0 is always calm. hmmlearn does the production fits. `baum_welch` is a
   from-scratch version, and a test checks that the two agree.
3. **Inference** (`hmm.py`): a forward filter gives P(state today | data up to today). hmmlearn has no
   public function for this.
4. **Walk-forward** (`walkforward.py`): refit after the last close of each year on all earlier data, then
   filter through the next year.
5. **Backtest** (`backtest.py`): vectorised pandas. A signal at one close earns the next day's return.
   Idle money earns the T-bill rate.
6. **Inference on Sharpe** (`stats.py`): paired stationary bootstrap and a circular-shift timing test.

`tests/test_no_lookahead.py` replaces all data after a cut-off with noise and checks that no signal
before the cut-off changes.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
python scripts/run_experiment.py    # about two minutes, writes reports/
python scripts/audit_original.py
python scripts/research.py          # about one minute
python scripts/evaluate_winner.py
python scripts/transfer_develop.py  # about one minute
python scripts/transfer_test.py     # about one minute
python scripts/momentum_develop.py         # two minutes, then three minutes each
python scripts/momentum_test.py
python scripts/momentum_refine.py
python scripts/momentum_cross_test.py
python scripts/momentum_emerging_test.py
python scripts/momentum_checks.py
python scripts/momentum_simple_rules.py
python scripts/momentum_robustness.py
python scripts/momentum_costs.py RAW_DIR   # needs the share files, see data/README.md
python scripts/momentum_commodity_test.py FUTURES_DIR   # needs pysystemtrade's price files
python scripts/momentum_commodity_periods.py
python scripts/futures_develop.py FUTURES_DIR   # three minutes, needs the same price files
python scripts/futures_test.py FUTURES_DIR      # two minutes
python scripts/futures_checks.py FUTURES_DIR
python scripts/make_figures.py
python scripts/verify_claims.py     # checks every number on this page
```

The data files are included, so no download is needed. Sources and checks: [data/README.md](data/README.md).

## Limitations

- SPY strategy: one asset. US equities since 1993 are a favourable sample, and SPY was chosen knowing that.
- 14-day volatility is built from overlapping windows, so consecutive observations are not
  independent given the state, as the model assumes. This makes regimes look more persistent.
- Daily returns have fatter tails than a Gaussian, so single large moves can flip the state.
- A signal computed from the close is traded at that close. Waiting one more day gives 1.14x.
- 145 position changes in 26.7 years is a small sample of decisions.
- Taxes are ignored.

## Development

First written with AI assistance (Gemini), then audited and rebuilt in December 2026 with Claude.
