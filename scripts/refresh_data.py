"""Rebuild the data file from Yahoo Finance. Needs `pip install -e ".[data]"`.

Yahoo revises adjusted prices, so refreshed results can differ slightly from the committed ones.
"""

import pandas as pd
import yfinance as yf

from regime_detection.experiment import ROOT


def close(ticker: str) -> pd.Series:
    frame = yf.download(ticker, start="1993-01-29", auto_adjust=True, multi_level_index=False)
    if frame.empty:
        raise RuntimeError(f"Yahoo returned no data for {ticker}")
    return frame["Close"]


spy, bill = close("SPY"), close("^IRX")
out = pd.DataFrame(
    {"spy_total_return_index": spy / spy.iloc[0] * 100, "tbill_3m_pct": bill.reindex(spy.index)}
)
out["tbill_3m_pct"] = out["tbill_3m_pct"].ffill().bfill()
out.index.name = "date"
out.round(6).to_csv(ROOT / "data/spy_tbill_daily.csv")
print(f"wrote {len(out)} rows to {out.index[-1].date()}")
