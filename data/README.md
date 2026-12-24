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
