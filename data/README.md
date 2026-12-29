# Data

`spy_tbill_daily.csv`, 1993-01-29 to 2026-09-21, one row per trading day.

- `spy_total_return_index`: SPY with dividends reinvested, rebased to 100. Chained from daily
  changes in adjusted close: [S&P 500 and NASDAQ 100: Daily Data](https://www.kaggle.com/datasets/guillemservera/sp500-nasdaq-spy-qqq-ohlcv-data)
  (Guillem SD, CC BY-NC 4.0) to 2024-04-12, then
  [Multi-Asset ETF Daily Returns](https://www.kaggle.com/datasets/waelelghazzawi/multi-asset-etf-returns-factor-benchmarks) (CC0).
- `tbill_3m_pct`: US Treasury 3-month par yield, percent per year, from
  [Canada and US Government Bond Yields](https://www.kaggle.com/datasets/johnnykhan1/canada-us-government-bond-yields).
  Forward-filled on 68 trading days when the Treasury published nothing.

Checks made when the file was built: on the 1,900 days both SPY sources cover, daily returns differ
by at most 0.023 percentage points. After April 2024, where only the second source exists, its
returns have a 0.994 correlation with Kenneth French's US market return (to 31 August 2026).

`python scripts/refresh_data.py` rebuilds the file from Yahoo Finance.
Because of the CC BY-NC source, this file is for non-commercial use.

# Multi-asset data

`multi_asset_daily.csv`, 1990-04-03 to 2026-09-21, on US stock trading days. Daily simple returns:

- `stocks`: Kenneth French's US market return until SPY starts (February 1993), then SPY as above.
- `bonds`: 10-year Treasury. A par bond repriced daily from the Treasury par yield, less 0.15% a year,
  until July 2002 and after 20 June 2024. Between those dates, the ETF IEF. On the 5,469 days with
  both, their correlation is 0.96 and annual means are 3.3% (repriced) and 3.7% (IEF).
- `gold`: London PM fix less 0.4% a year until January 2007, then the ETF GLD.
- `cash`: yesterday's 3-month Treasury yield divided by 252.
- `vix`: VIX close.

Kaggle sources: `tzamrik/does-risk-grow-with-the-square-root-of-time-data`,
`johnnykhan1/canada-us-government-bond-yields`, `nitirajkulkarni/ief-stock-performance`,
`lsind18/daily-london-metal-fix-prices`, `paulhoyle/cross-asset-etf-dataset`,
`waelelghazzawi/multi-asset-etf-returns-factor-benchmarks`,
`guillemservera/vix-cboe-volatility-index-daily-updated`, `joebeachcapital/vix-cboe-volatility-index`.

# US history and country funds

- `us_1926_daily.csv`, July 1926 to October 2026: US market, T-bill return and 12 industries, daily, from the
  [Kenneth French data library](https://www.kaggle.com/datasets/vhulendaphiriga/fama-french-daily-industry-returns)
  (copyright Eugene F. Fama and Kenneth R. French; CRSP data). It agrees with a second copy to within 0.2 percentage points a day.
- `country_etfs_daily.csv`, March 1996 to 1 April 2020: daily returns with dividends, in dollars, of 20 iShares country
  funds, from [Stock Market Dataset](https://www.kaggle.com/datasets/jacksoncrow/stock-market-dataset) (Yahoo Finance prices).
  Three funds (Korea, Taiwan, Brazil) start in 2000. `cash` is the T-bill return from the file above.

# Momentum factors

`momentum_daily.csv`, November 1926 to August 2025: daily momentum factor returns for the US, Europe, Japan and Asia Pacific
without Japan, and the market return above T-bills for the last three, in dollars. From the Kenneth French data library
through [Fama-French Factors and Portfolios](https://www.kaggle.com/datasets/nikitamanaenkov/famafrench-factors-and-portfolios)
(copyright Eugene F. Fama and Kenneth R. French). The factor buys past winners and shorts past losers, with no trading costs.

# Stock indices and currencies

`global_markets_daily.csv`, January 2005 to December 2026: daily price returns of 24 countries' stock indices (local currency, no
dividends) and 23 currencies against the dollar (spot, no interest), from
[Global Financial Markets Daily](https://www.kaggle.com/datasets/akibshaikh07/global-financial-markets-daily-2005-2026) (Yahoo Finance).
Closing prices are carried forward up to 5 days. For currencies, moves over 10%, and moves over 4% that reverse the next day, are
treated as misprints and set to zero. Left out before any strategy was run: currencies with pegs or very high inflation, and three (Chile, Colombia, Indonesia)
with over 20 misprints.

# Emerging markets momentum

`emerging_momentum_daily.csv`: momentum factor and market returns built by `scripts/build_emerging.py` from the daily share prices in
[India](https://www.kaggle.com/datasets/stoicstatic/india-stock-data-nse-1990-2020),
[Taiwan](https://www.kaggle.com/datasets/ernie55ernie/historical-price-for-taiwan-listed-and-otc-stocks),
[Indonesia](https://www.kaggle.com/datasets/bestagi/indonesia-stock-marketidx-price-data),
[Saudi Arabia](https://www.kaggle.com/datasets/aldukhi2/saudi-daily-stocks-history-test),
[Poland](https://www.kaggle.com/datasets/hadzio/warsaw-stock-exchage-onbalance-volume-obv) and
[Brazil](https://www.kaggle.com/datasets/ronaldoaf/brazil-stock-exchange-historical-quote-19952019). The raw files (about 2.5 GB) are not in the repository.

## Futures prices (not copied here)

Round 7 reads 27 commodity futures from `data/futures` in [pysystemtrade](https://github.com/robcarver17/pysystemtrade) at commit bbf5cf823e16
(GPL-3 licence). `scripts/build_commodities.py` lists the contracts and turns prices into returns. The daily results are in `reports/momentum_daily_commodity.csv`.

Round 8 reads 68 futures markets from the same files and commit, listed in `scripts/build_futures.py`. Its daily results are in `reports/futures_daily.csv`.

Round 9 reads two public Hugging Face datasets at the revisions given in `scripts/build_funding.py`: daily perpetual futures from `takashi-doyle/binance-futures-daily-every-coin` (CC-BY-4.0)
and hourly coin prices from `attendantelectro/binance-spot-hourly-265` (CDLA-Sharing-1.0). The prices are not copied here. Its daily results are in `reports/funding_test_daily.csv`.

Round 12 adds `ironflow/hyperliquid-funding` and `ironflow/hyperliquid-candles-1h` (both CC-BY-NC-4.0) at the revisions given in `scripts/build_gaps.py`. The prices are not copied here. Its daily results are in `reports/gaps_test_daily.csv`.
