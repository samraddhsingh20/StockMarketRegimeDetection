"""Loading prices and building features. Everything here uses only past and present data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def load_prices(path: str | Path) -> pd.DataFrame:
    """Return daily `asset` and `cash` simple returns, plus the price index."""
    raw = pd.read_csv(path, parse_dates=["date"], index_col="date")
    if not (raw.index.is_monotonic_increasing and raw.index.is_unique):
        raise ValueError("dates must be sorted and unique")
    if raw.isna().any().any():
        raise ValueError("data file contains missing values")
    if (raw["spy_total_return_index"] <= 0).any():
        raise ValueError("prices must be positive")

    price = raw["spy_total_return_index"]
    # The bill yield known at yesterday's close is what cash earns today.
    cash = raw["tbill_3m_pct"].shift(1) / 100 / TRADING_DAYS
    frame = pd.DataFrame({"price": price, "asset": price.pct_change(), "cash": cash})
    return frame.iloc[1:]


def build_features(prices: pd.DataFrame, volatility_window: int) -> pd.DataFrame:
    """Daily log return and annualised trailing volatility; row t uses data up to t only."""
    log_return = np.log1p(prices["asset"])
    volatility = log_return.rolling(volatility_window).std() * np.sqrt(TRADING_DAYS)
    return pd.DataFrame({"log_return": log_return, "volatility": volatility}).dropna()
