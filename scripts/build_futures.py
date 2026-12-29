"""Futures prices, carry and trading costs from pysystemtrade's files (GPL-3, not copied here).

Get the files with: git clone https://github.com/robcarver17/pysystemtrade
"""

from pathlib import Path

import pandas as pd

# One contract per product, chosen on data quality and cost alone: at least 8 years of prices,
# unchanged on at most 10% of days, and a round trip costing at most a tenth of a day's movement.
UNIVERSE = {
    "ags": ["SOYOIL", "SUGAR11", "COTTON2", "SOYMEAL", "WHEAT_mini", "CORN_mini", "LIVECOW",
            "LEANHOG", "FEEDCOW", "CANOLA", "SOYBEAN_mini", "COFFEE"],
    "metals": ["SILVER", "PLAT", "GOLD", "PALLAD", "COPPER", "IRON"],
    "energy": ["HEATOIL", "GASOILINE", "CRUDE_W_mini", "GAS_US_mini"],
    "bonds": ["US20", "US10", "US5", "US2", "GILT", "SOFR", "EURIBOR-ICE", "CAD10", "JGB", "BUND",
              "BOBL", "SHATZ", "BTP", "OAT", "KR10", "KR3"],
    "equity": ["SP500", "NASDAQ", "DOW", "SP400", "RUSSELL", "FTSE100", "DAX", "CAC", "AEX", "IBEX",
               "SMI", "EURO600", "HANG", "TOPIX", "NIKKEI", "MSCISING", "FTSECHINAA", "KOSPI"],
    "fx": ["CAD", "CHF", "GBP", "JPY", "AUD", "EUR", "MXP", "BRE", "ZAR", "NOK", "SEK", "NZD"],
}  # fmt: skip
CLASS = {name: group for group, names in UNIVERSE.items() for name in names}


def _daily(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.groupby(frame.index.normalize()).last()


def _years(contract: pd.Series) -> pd.Series:
    """Delivery month of a contract code such as 19991200, in years."""
    code = contract.astype(float) // 100
    return code // 100 + (code % 100) / 12


def load(futures: Path, last: str | None = None) -> dict[str, pd.DataFrame]:
    """Daily tables, one column per market. `last` hides every later day."""
    config = pd.read_csv(futures / "csvconfig/instrumentconfig.csv", index_col=0)
    spread = pd.read_csv(futures / "csvconfig/spreadcosts.csv", index_col=0)["SpreadCost"]
    tables: dict[str, dict] = {k: {} for k in ("adjusted", "price", "carry", "rolled")}
    cost = {}  # share of today's price, so that it scales back through history
    for name in CLASS:
        adjusted = pd.read_csv(
            futures / f"adjusted_prices_csv/{name}.csv", index_col=0, parse_dates=True
        ).dropna()
        raw = pd.read_csv(
            futures / f"multiple_prices_csv/{name}.csv", index_col=0, parse_dates=True
        )
        tables["adjusted"][name] = _daily(adjusted).iloc[:, 0]
        both = raw.dropna(subset=["PRICE", "CARRY"])
        gap = _years(both["CARRY_CONTRACT"]) - _years(both["PRICE_CONTRACT"])
        yearly = ((both["PRICE"] - both["CARRY"]) / gap.where(gap != 0)).dropna()
        tables["carry"][name] = _daily(yearly.to_frame()).iloc[:, 0]
        held = _daily(raw[["PRICE", "PRICE_CONTRACT"]].dropna())
        tables["price"][name] = held["PRICE"]
        code = held["PRICE_CONTRACT"]
        tables["rolled"][name] = (code != code.shift(1)) & code.shift(1).notna()
        row, size = config.loc[name], config.loc[name, "Pointsize"]
        fee = (row["PerBlock"] + row["Percentage"] * held["PRICE"].iloc[-1] * size) / size
        # Twice the quoted cost of one trade, plus commission.
        cost[name] = (2 * spread[name] + fee) / abs(held["PRICE"].iloc[-1])
    adjusted = pd.DataFrame(tables["adjusted"]).sort_index()
    adjusted = adjusted[adjusted.index.dayofweek < 5].loc[:last]
    count = adjusted.notna().sum(axis=1)
    adjusted = adjusted[count >= 0.5 * count.rolling(60, min_periods=1).median()]
    days = adjusted.index
    price = pd.DataFrame(tables["price"]).reindex(days).ffill()
    return {
        "adjusted": adjusted.ffill(limit=5),
        "price": price,
        "carry": pd.DataFrame(tables["carry"]).reindex(days).ffill(limit=30),
        "rolled": pd.DataFrame(tables["rolled"]).reindex(days).fillna(False).astype(bool),
        "cost": pd.Series(cost).to_frame("cost"),
    }
