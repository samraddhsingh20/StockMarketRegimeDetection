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

## Outcome of round 5 (added after it)

- The Sharpe difference is **+0.19** (0.21 against 0.02), but its 95% interval is -0.003 to +0.38. **Just short of significant, so not a pass.**
- No ratio is quoted, because the benchmark earned almost nothing.
- The HMM did beat volatility scaling here: +0.18, with a 95% interval of +0.05 to +0.31, and a stricter one of +0.02 to +0.34.
- The gain comes from stock indices. Currencies show no clear effect.

# Round 6: shares in six emerging markets

Written and committed before any momentum return of these countries was computed. Only coverage, dates and the count of extreme moves were checked.

**Reason.** The version of round 5 has not yet been tested where momentum itself earns a return. Kenneth French's regions cover developed markets only, so emerging markets are both unseen here and a
different group of investors.

**Version.** Exactly that of round 5. Nothing was developed or changed.

**Data.** Daily share prices for India (1996-2021), Taiwan (2000-2026), Indonesia (2005-2025), Saudi Arabia (2001-2020), Poland (1991-2019) and Brazil (1995-2019). These are all the emerging
markets found on Kaggle with at least ten years of prices for at least 50 liquid shares. Turkey was left out because its file covers six years.

**Factor.** Each day, the 100 most traded shares by median value over the previous 250 days, and at least 50. Long the third with the highest return from day -250 to -21, short the lowest third, equal weights.
Moves over 35% in a day are unadjusted splits or misprints and are set to zero. The market is the average of the same shares. `scripts/build_emerging.py`.

**Headline.** Sharpe of the six managed factors, pooled at equal risk, divided by that of the same pool with constant exposure.

**Pass marks.** "1.5x" if the ratio is at least 1.5 and the benchmark's Sharpe is at least 0.2. Significant if the 95% interval of the difference is above zero, with a 99% interval reported because this is the
fifth single-shot test. Credited to the HMM only if it beats volatility scaling with the same smoothing.

**Known limits.** The Taiwan, Indonesia and Saudi files mostly hold companies that still existed at the end, so failures are missing. Shorting was difficult or forbidden in several of these markets, so this is a test of the
idea and not of a strategy someone could have run. Trading inside the factor is free for both sides.

## Outcome of round 6 (added after it)

- **1.75x** the unmanaged factor (Sharpe 1.11 against 0.63). **All pass marks met.**
- The difference is +0.48, with a 95% interval of +0.28 to +0.67 and a 99% interval of +0.21 to +0.75.
- The HMM beat volatility scaling (0.84) by 0.27, with a 99% interval of +0.08 to +0.48.
- It improved the Sharpe in all six countries.
- 1998 has only 37 days of data, all from Brazil, and unmanaged momentum lost money in them. Without them the ratio is 1.68x.
- Checks made afterwards are in `reports/momentum_checks.csv`. The ratio falls to 1.42x without 2008-2009, and to 1.47x at five times the assumed cost.
- One country's factor (Taiwan) was recomputed on 250 random days with separate code, and matched to rounding.

- **Added later:** the plan named only volatility scaling as the rival, because it was the best simple rule in development. Three other rules were run after the test
  (`scripts/momentum_simple_rules.py`). Market trend plus volatility scaling got 1.70x, and the HMM's lead over it (0.03, interval -0.19 to +0.25) is not
  significant. The pass mark for crediting the HMM was met as written, but a wider comparison does not show that the HMM is needed.

- **Added later: costs.** Charging for every share traded (`scripts/momentum_costs.py`), the HMM portfolio as tested earns nothing at 22 bps per trade, and less if
  borrowing is charged. Published costs in these markets were 32 to 60 bps in 2007-2008. The 1.75x is therefore a result before trading costs.

**Research stops here.** The version is fixed, and no further rounds were run after a clean pass.

# Round 7: commodity futures, with every cost included

Written and committed before any momentum return of these contracts was computed. Only coverage, dates, contract switches and the count of extreme moves were checked.
This reopens the research after round 6 was closed, for one reason: the 1.75x of round 6 did not survive the cost of trading each share. It is the last round.

**Question.** Does the same version still help where trading is cheap and shorting is free of borrowing cost?

**Data.** 27 commodity futures from the price files of the open-source [pysystemtrade](https://github.com/robcarver17/pysystemtrade) project (commit bbf5cf823e16), 1970 to March 2024. Returns come from
prices adjusted for the switch between contracts, divided by the price of the contract held. One contract per product, with at least 15 years of prices, unchanged on at most 10% of days.
Nothing in this repository has used commodity momentum. Bonds were left out before the test: there are nine or more markets only from about 2001, and most move together.

**Factor.** As before: long the third with the highest return from day -250 to day -21, short the lowest third. Each contract is scaled to the same volatility, as is usual for futures.
Trades are spread over 21 days, as in the cheaper version of round 6. Weights and exposures decided at one close are traded at the next.

**Model.** The version of rounds 5 and 6, unchanged, learning from US share momentum only.

**Costs, both sides.** 5 bps of the value traded in every contract, on every trade, including rebalancing. A switch to the next contract counts as two trades. Also reported at 0, 10 and 20 bps.

**Pass marks, at 5 bps.**

- "1.5x" if the ratio to the same portfolio with constant exposure is at least 1.5, the benchmark's Sharpe is at least 0.2, and the 95% interval of the difference is above zero.
- This is the sixth single-shot test, so a 99.2% interval is reported too.
- Credited to the HMM only if it also beats market trend plus volatility scaling, the best simple rule of round 6, with a 95% interval above zero.

**Expectation.** A pass is unlikely. The model learned from shares, whose momentum crashes when the whole market rebounds. Commodities share less of a common market, so their crashes may look different.

**Whatever happens, this is reported and research stops.**

## Outcome of round 7 (added after it)

- **1.30x** after all costs (Sharpe 0.52 against 0.40). **Below the 1.5 mark, so not a pass.**
- The difference is +0.12. Its 95% interval is just above zero (+0.006 to +0.227), and the stricter one is not (-0.03 to +0.26).
- **Not credited to the HMM.** Its lead over trend plus volatility scaling is 0.02, with an interval of -0.13 to +0.17.
- Before the run, the script was rehearsed on prices with random signs, and the bootstrap was limited to the comparisons shown to save time. Nothing else changed.

**Research is closed.** The version has now been tested on shares, indices, currencies and commodities. Further rounds on what is left would mostly be a search for a lucky number.

# Round 8: regimes as the trading signal, across futures markets

Written and committed before any strategy return after 1999 was computed from this data. Only coverage, dates and the size of extreme daily moves were checked after 1999,
and the script was rehearsed on prices with random signs. Research was closed after round 7. It was reopened on 29 December 2026 because the project's owner asked for a strategy that
makes money after costs and beats a simple trend rule. This is a new strategy, not another version of the earlier one.

**Idea.** Rounds 1 to 7 used regimes to change the size of a bet. Here the regime is the bet. Each futures market is assumed to be in a hidden up or down spell. The HMM turns past returns
into the probability of each, and the position follows it: long when an up spell is likely, short when a down spell is. That is trend following, derived from a model. It is combined
with **carry**, the return a futures position earns if prices along its curve stay put. Both ideas are well known (Moskowitz, Ooi and Pedersen, 2012; Koijen, Moskowitz, Pedersen and Vrugt, 2018).

**Data.** 68 futures markets in six classes: farm goods, metals, energy, bonds, shares and currencies, from [pysystemtrade](https://github.com/robcarver17/pysystemtrade) at commit bbf5cf823e16.
One contract per product, chosen on history, data quality and cost only (`scripts/build_futures.py`).

**Development.** Data up to 31 December 1999 only. 62 versions, all listed in `reports/futures_versions.csv`. Together with the earlier studies that makes 802.

**Chosen version**

- One HMM for all markets: two regimes with one shared variance, fitted by Baum-Welch on returns in units of each market's volatility, and on their mirror image, so up and down are treated alike.
  Daily moves are cut at 1.5 units. Refitted every five years on earlier data only. The signal is smoothed over 5 days.
- Carry: the yearly slope of the futures curve per unit of risk, averaged over 90 days.
- Equal weights on the two signals. Equal risk to each class, then to each market in it. A position moves only when it is 30% of its usual size away from target.
- Decided at one close, traded at the next.

In development, refitting as above, it had a Sharpe of 1.24 after costs in 1980-1999, against 0.99 for the simple trend rule. These are **not** results.

**Costs.** Every trade pays twice the cost quoted in the data, plus commission, and never less than 3% of the market's usual daily move. Rebalancing for volatility and both trades of each switch of contract
are charged. Also reported at half, double and no cost.

**Test, once.** January 2000 to 28 March 2024.

**Benchmarks, all after the same costs**

1. **Simple trend rule:** long if the price is above its level a year ago, short if below, same markets, risk and buffer. It was the best simple trend rule in development.
2. **Buy and hold:** S&P 500 futures.
3. Also shown: buy and hold of all 68 markets, each signal alone, and the simple trend rule plus carry.

**Pass marks**

- Makes money: the 95% interval of the Sharpe after costs is above zero.
- Beats the simple trend rule: the 95% interval of the difference is above zero. A 99.3% interval is reported too, because this is the seventh single-shot test.
- Beats buy and hold of the S&P 500: same rule.
- The HMM is credited only if regimes plus carry beats trend plus carry, with a 95% interval above zero.

**Known limits, stated in advance.** Published research says trend following and carry worked over much of this period, and that trend weakened after 2009, so choosing these ideas was not blind to the test years.
Round 7 used some of the same commodity prices. The list of markets comes from what one trader's files hold today, so markets that were delisted may be missing.

**Expectation.** It should make money and beat buy and hold. Beating trend is likely in size but may not be significant, because the two are closely related. In development, the HMM added almost
nothing over a simple trend rule once carry was in both (1.24 against 1.22).

**Whatever happens, it is reported.**

## Outcome of round 8 (added after it)

Sharpe after costs, 2000 to 28 March 2024: **1.05** for regimes plus carry, 0.82 for the simple trend rule, 0.35 for S&P 500 futures.

| Pass mark | Result | Met? |
|---|---|---|
| Makes money | 95% interval 0.63 to 1.49 | **Yes** |
| Beats buy and hold of the S&P 500 | +0.70, interval +0.10 to +1.27. The 99.3% interval, -0.12 to +1.53, includes zero | **Yes**, at 95% |
| Beats the simple trend rule | +0.23, interval -0.02 to +0.50 | No, just short |
| The HMM is credited | +0.10 over trend plus carry, interval -0.10 to +0.31 | No |

The version is not changed after seeing this. Checks made afterwards are in `reports/futures_checks.csv`.

# Round 9: hedged funding income on crypto perpetual futures

Written and committed before anything after 2023 was read.

**Why.** After costs, the best result so far is a Sharpe of 1.05. Trend and carry on futures do not reach 1.5. This round tries another source of return, with a target of **1.5 after costs**.

**The trade.** A perpetual future has no expiry. Its buyers and sellers pay each other a "funding" fee that keeps it near the coin's price. Buying the coin and shorting the same amount of its perpetual earns
the fee with almost no price risk. The fee is high in some spells and below the return on cash in others.

**Data.** Daily perpetual futures including contracts that have ended, and hourly coin prices, both from public datasets (revisions in `scripts/build_funding.py`). Development used November 2020 to December 2023.

**Versions tried.** About 185 in development, so about 985 in this repository in total. They include price trend, momentum, reversal and volume signals on the same futures, which reached 0.6 to 1.3 at best and were dropped.
A fault was found on the way: on 20 April 2021 the exchange was closed at midnight, coin prices were missing, and the first simulator booked the futures leg without its hedge. It was fixed, and every rule kept or used as a comparison was rerun.

**The rule, fixed.** `spell_strategy` in `src/regime_detection/funding.py`.

- Universe: the 30 most traded coins over the past month, by the smaller of coin and futures volume.
- Regimes: a two-state Gaussian HMM on the average funding of those coins above the cost of capital. Refitted every three months on earlier days only. Its transition matrix gives the income expected over the next 20 days.
- Market switch: on when that expected income repays the cost of getting in and out, off when it falls below zero.
- Coins: held while their own 14-day average funding is above the cost of capital, entered when it also repays the two trades.
- Equal sizes, at most 10% of capital in a coin. Decided at one midnight UTC, traded at the next.

**Costs.** 20 basis points for each trade of the pair (fees 15, spread and slippage 5). The Treasury bill rate is charged on all the money tied up: the coin in full plus a third as margin. Profit is measured above cash.
Also reported at double cost and one day later. A coin with no price for four days is closed at a 1% loss.

**Test, once.** 1 January 2024 to 30 September 2026, where the coin prices end.

**Pass marks**

1. Sharpe after costs of at least 1.5.
2. Its 95% interval is above zero. A 99.4% interval is reported too, because this is the eighth single-shot test.
3. Beats holding the same hedged position all the time, with a 95% interval above zero.
4. The HMM is credited only if the rule beats the same coin rule without the market switch, with a 95% interval above zero.

**Known limits, stated in advance**

- It is not a blind choice. It is public knowledge that funding was high in early and late 2024.
- A Sharpe ratio flatters this trade. Daily moves are small, but the real risk is rare and large: an exchange that fails, a frozen withdrawal, a forced close. None of these is in the prices, so the Sharpe is not comparable with 1.05 on regulated futures.
- The return in development came mostly from 2021. Funding fell as more money did this trade, so returns above cash may be small even if the Sharpe is high.
- Some large coins are missing from the coin price dataset.

**Expectation.** Positive, with a lower Sharpe than in development. The market switch barely changed the coin rule in development (4.25 against 4.28, and 2.4 against 2.3 at double cost), so mark 4 will probably be missed.

**Whatever happens, it is reported.**

## Outcome of round 9 (added after it)

Sharpe after costs and above cash, January 2024 to September 2026: **2.45** for regimes plus coin funding, 0.58 for the same rule without the HMM, -5.50 for holding the hedged position all the time.

| Pass mark | Result | Met? |
|---|---|---|
| Sharpe of at least 1.5 | 2.45 | **Yes** |
| 95% interval above zero | -0.76 to 4.83. The 99.4% interval is -1.42 to 5.77 | No |
| Beats always on | +7.95, interval +5.40 to +11.91 | **Yes** |
| The HMM is credited | +1.86, interval -0.45 to +3.15 | No |

**The evidence is thin.** The rule held positions on 12% of days and made 3.4% above cash in total. Without its best 60 days in a row, in early 2024, it made nothing. It has held nothing since January 2025.
At 30 basis points a trade the Sharpe is 1.39, and at double cost 0.54.

The first run printed empty intervals, because some resamples hold only idle days and their Sharpe is undefined. They now count as zero. Nothing else changed. A separate implementation from the raw files gave 2.447 as well.

# Round 10: a crypto futures portfolio, from research to paper trading

Written and committed before any price signal was computed on data after 2023.

**Why.** Round 9 earned its profit in one 60-day spell. A strategy that is worth deploying needs many independent bets. This round trades up to 30 coins at once, long and short.

**Data.** The daily perpetual futures of round 9, all contracts including those that have ended, from 2021. Coin prices stand in for 2017 to 2020. Development used October 2017 to December 2023.

**What has been seen of the test years.** Round 9 used 2024 to 2026 for its funding rule, and printed the Sharpe of holding bitcoin in each year. No price signal has been run on them. So the data is not fully unseen, but this strategy's result is not known.

**Versions tried.** About 130 in development, so about 1,115 in this repository in total. Hourly signals were tried and dropped: faster trading lost more to costs than it earned.

**The rule, fixed.** `target_weights` in `src/regime_detection/crypto/strategy.py`, traded by `simulate.py`.

- Universe: the 30 most traded coins of the past month that are at least 60 days old.
- Relative strength: where each coin sits in its price range of the past 15 to 40 days, against the average coin. Weight 1.
- Market regime: a two-state HMM of up and down spells, shared by all coins. The average coin's state sets one position in the whole market. Weight 0.5.
- Carry: long coins with low funding, short coins with high funding, over 7 days. Weight 0.5.
- Low volatility: long calm coins, short wild ones. Weight 0.5.
- Calm or stressed: a second two-state HMM reads the average coin's move and the spread between coins. A signal gets up to 1.5 times its weight in its own regime and down to 0.5 times in the other. The first two belong to calm markets, the last two to stressed ones.
- Sized for 15% yearly volatility, at most 25% of equity in a coin and 200% in total. HMMs are refitted each January on earlier days.
- Decided at one midnight UTC, traded at the next.

**Costs.** 7 basis points a trade for the five most traded coins, 10 for the next fifteen, 15 for the rest: a 5 point exchange fee plus spread and slippage. Funding is paid or received as it was. Also reported at two and three times these costs, and traded two days later.

**Development, July 2018 to December 2023** (not a result): Sharpe 2.24 after costs, 1.88 at double cost, 2.08 with fixed weights, 2.12 with no HMM at all, 0.62 for holding bitcoin.

**Test, once.** 1 January 2024 to 26 December 2026.

**Pass marks**

1. Sharpe after costs of at least 1.5.
2. Its 95% interval is above zero. A 99.4% interval is reported too, because this is the ninth single-shot test.
3. Beats holding every coin at the same risk, with a 95% interval above zero.
4. The calm or stressed HMM is credited only if it beats fixed weights, with a 95% interval above zero. The two HMMs together are credited only if the rule beats the version with no HMM in the same way.

**Known limits, stated in advance.** Coin prices before 2021 come from a list that favours coins that lasted, so development is flattered. 2022 was weak. Trading with borrowed size on one exchange carries the risk that the exchange fails, which is not in the prices.

**Expectation.** A lower Sharpe than in development, perhaps 1.0 to 1.5. The HMM's own part will probably not be significant over three years.

**Whatever happens, it is reported.**

## Outcome of round 10 (added after it)

Sharpe after costs, January 2024 to 26 December 2026: **0.64** for the regime-weighted portfolio. 1.29 with fixed weights, 1.50 with no HMM at all, -0.24 for holding every coin, 0.16 for holding bitcoin.

| Pass mark | Result | Met? |
|---|---|---|
| Sharpe of at least 1.5 | 0.64 | No |
| 95% interval above zero | -0.97 to 2.13 | No |
| Beats holding every coin | +0.89, interval -0.59 to +2.32 | No |
| The calm or stressed HMM is credited | -0.64, interval -1.32 to -0.01 | **No, it did harm** |
| The two HMMs together are credited | -0.85, interval -1.60 to -0.11 | **No, they did harm** |

**Why it failed.** In development relative strength made twice as much per unit of risk in calm markets as in stressed ones. After 2023 it did as well in both (1.46 calm, 1.64 stressed). The tilt cut it at the wrong times. The pattern it was built on was chance.

A separate implementation from the raw files gave 1.52 for the version with no HMM, with daily returns correlated 0.999.

# Round 11: is the version without an HMM real?

Written and committed before the coins below were looked at after 2023.

**Why.** The version with no HMM scored 1.50 in round 10, but it was a comparison there and not the entry. Choosing it now is choosing with hindsight. It needs evidence from data no test has used.

**The test.** The same rule and settings on the **50 coins ranked 31 to 80 by volume**, January 2024 to 26 December 2026. No round has read them after 2023. The years are the same, but the coins are not, and in development the two sets of daily profits had a correlation of only 0.37. Costs are 15 basis points a trade, as before for coins of this size. 20 and 30 are also reported.

**Development, February 2021 to December 2023:** Sharpe 0.97 on these coins, 0.68 at 20 basis points. 12 more runs, so about 1,127 in total.

**Pass mark.** Sharpe after costs above zero with a 95% interval above zero. The rule goes into paper trading either way, on the top 30 coins, and the plan says which result it had.

**Expectation.** Positive, near 0.7. Three years are too few for that to be significant.

## Outcome of round 11 (added after it)

Coins ranked 31 to 80, January 2024 to 26 December 2026: Sharpe after costs **0.49**, 95% interval -0.83 to 1.68. **The mark is not met.** The result is positive but could be chance. It is 1.19 before costs, 0.26 at 20 basis points a trade and -0.21 at 30.
Its daily profits have a correlation of 0.33 with the top 30 coins. Relative strength alone made nothing after costs here (0.09), so the edge on smaller coins is mostly in carry and low volatility.

**What goes into paper trading.** Two books on live prices: `simple`, with no HMM, and `regime`, with both HMMs. The second failed, and runs so that the comparison goes on with prices nobody has seen. No rule changes from here.

**What would count as success.** After one year of paper trading, the simple book is judged on its Sharpe after real order-book costs. One year is short: even a true Sharpe of 1.0 has about a one in six chance of a losing year.

# Round 12: funding gaps between two exchanges, forecast by an HMM

Written on 29 December 2026, before any 2024 to 2026 gap between these exchanges was opened.

**The goal.** A crypto strategy whose trades come from an HMM fitted by Baum-Welch, with a Sharpe above 2 after costs.

**The trade.** The same perpetual future trades on Binance and Hyperliquid with different funding fees. Short the exchange that pays the higher fee and buy the other. The coin's price cancels and the difference between the two fees is earned. `src/regime_detection/gaps.py`.

**The rule**

- A 7-state HMM, fitted by Baum-Welch on all coins together, reads the 3-day average gap. States are mirrored around zero. Its transition matrix gives the average gap expected over the next 14 days.
- A moving average with a 5-day half-life, times the share of it that lasted in past data, is the forecast without an HMM.
- The strategy trades on the average of the two forecasts. It enters when that income repays both trades within 14 days and beats cash on the money tied up. It leaves when the forecast changes sign.
- Coins with over $10 million of daily Binance volume and 20 days of prices on both exchanges. At most 10% of capital in a coin per leg, 100% in total per leg.
- Decided at one midnight UTC, traded at the next. Both parts are refitted at the end of December 2023 and then every three months, on earlier days only.

**Costs.** For both legs of one trade: 20 basis points when Binance volume is over $500 million a day, 30 over $50 million, 45 below. Getting in and out costs twice that. The T-bill rate is charged on capital equal to one leg. A coin that stops trading is closed at a 1% loss.

**Prices.** Hyperliquid's traded prices are public only from May 2025. Before that its price is rebuilt from the coin price and the premium it published each hour. This hides part of the noise of trading there.

**Development, 15 July to 31 December 2023** (not a result): Sharpe 15.8 from daily profits and 4.8 from 28-day profits, 19% a year. Without the HMM 14.3 and 4.4. With the HMM alone 14.8 and 5.7. Between Binance and Bybit in 2021 to 2023 the same rule had 2.18, against 2.15 without the HMM, nearly all of it earned in 2021. A daily Sharpe flatters this trade, because one day's funding is much like the next day's.

**Tried on the way, all on data to 2023:** about 210 backtests and 90 event averages: HMMs on coin moves at 4, 8 and 24 hours, HMMs with several inputs, fading sharp moves, and funding gaps on two exchange pairs. With earlier rounds that is about 1,430 versions.

**Test, once.** 1 January 2024 to 30 July 2026, the end of the public Hyperliquid data.

**Pass marks**

1. Sharpe after costs above 2, from daily profits and also from 28-day profits.
2. The Sharpe's 95% interval is above zero. A 99.55% interval is reported too, because this is the eleventh single-shot test. Blocks of 60 days.
3. The HMM is credited only if the rule beats the same rule without it, with a 95% interval above zero for the difference. If it is ahead but the interval includes zero, that is said.

**Also reported:** the HMM alone, double cost, one day later, each year, only the months with traded Hyperliquid prices, and only coins with at least $1 million of daily volume on Hyperliquid in those months.

**Known limits, stated in advance.** The Sharpe does not contain the risk of an exchange failing, freezing withdrawals or closing one leg by force, as Hyperliquid did to many winning shorts on 10 October 2025. The money is split between two exchanges, so a large move needs cash sent from one to the other. Gaps draw competitors and may have shrunk. Coins that no longer trade are included when the sources have them.

**Expectation.** Less than in 2023. The HMM's own part is likely to be small and may not be significant.

**Whatever happens, it is reported.**

## Outcome of round 12 (added after it)

Sharpe after costs and above cash, January 2024 to July 2026: **1.40** from daily profits and **0.56** from 28-day profits. The same rule without the HMM had 2.16 and 0.85. The HMM alone had -0.81.

| Pass mark | Result | Met? |
|---|---|---|
| Sharpe above 2, daily and 28-day | 1.40 and 0.56 | No |
| 95% interval above zero | -1.89 to 4.65. The 99.55% interval is -2.82 to 5.94 | No |
| The HMM is credited | -0.76, interval -1.57 to 0.00 | No, it cost money |

**Why it failed.** The gaps closed. Among coins with over $10 million of daily volume, the median gap was 7.0 basis points a day in 2023 and 1.8 from 2024 on. The profit all came in 2024 (Sharpe 6.10). 2025 lost (-2.53) and so did 2026 (-2.61). The HMM learned its levels while gaps were wide, so it expected gaps to last longer than they then did, and it paid for more trades.

At double cost the Sharpe is -2.85. One day later it is 1.04.

**What this says about round 9.** Funding income is smooth from day to day, so a daily Sharpe flatters it. Measured from 28-day profits, the 2.45 of round 9 is 0.74.

The first run stopped on a date-selection error before it printed anything. A separate implementation, with its own Baum-Welch and its own accounts, gave 1.43 for the rule and 2.16 without the HMM.
