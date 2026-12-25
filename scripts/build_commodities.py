"""Commodity futures returns from the price files of pysystemtrade (GPL-3, not copied here).

Get the files with: git clone https://github.com/robcarver17/pysystemtrade
"""

from pathlib import Path

import numpy as np
import pandas as pd

# One contract per product: at least 15 years of prices, and unchanged on at most 10% of days.
PRODUCTS = [
    "OJ", "SOYOIL", "SUGAR11", "COTTON2", "COCOA", "OATIES", "SOYMEAL", "WHEAT_mini", "CORN_mini",
    "SOYBEAN_mini", "LIVECOW", "LEANHOG", "FEEDCOW", "CANOLA", "RICE", "COFFEE", "ROBUSTA",
    "SILVER", "PLAT", "GOLD-mini", "PALLAD", "COPPER",
    "HEATOIL", "GASOILINE", "CRUDE_W_mini", "GAS_US_mini", "COAL",
]  # fmt: skip
MISPRINT = 0.5


def _daily(file: Path, column: str) -> pd.Series:
    s = pd.read_csv(file, index_col=0, parse_dates=True)[column].dropna()
    return s.groupby(s.index.normalize()).last()


def panel(futures: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily returns on notional, and True on days a contract is switched for the next one."""
    adjusted, held, contract = {}, {}, {}
    for p in PRODUCTS:
        adjusted[p] = _daily(futures / f"adjusted_prices_csv/{p}.csv", "price")
        held[p] = _daily(futures / f"multiple_prices_csv/{p}.csv", "PRICE")
        contract[p] = _daily(futures / f"multiple_prices_csv/{p}.csv", "PRICE_CONTRACT")
    adjusted = pd.DataFrame(adjusted)
    count = adjusted.notna().sum(axis=1)
    days = count.index[count >= 0.5 * count.rolling(60, min_periods=1).median()]
    adjusted = adjusted.reindex(days).ffill(limit=5)
    price = pd.DataFrame(held).reindex(days).ffill(limit=5)
    returns = adjusted.diff() / price.shift(1).where(price.shift(1) > 0)
    returns = returns.mask(returns.abs() > MISPRINT, 0.0)
    code = pd.DataFrame(contract).reindex(days).ffill()
    rolled = code.ne(code.shift(1)) & code.shift(1).notna()
    return returns, rolled


def equal_risk(returns: pd.DataFrame, target_vol: float = 0.1) -> pd.DataFrame:
    """Multiplier that gives every contract the same risk, from volatility up to each close."""
    vol = returns.rolling(60, min_periods=40).std() * np.sqrt(252)
    return (target_vol / vol.clip(lower=0.02)).ffill(limit=5)
