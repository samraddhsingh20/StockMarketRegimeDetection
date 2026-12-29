"""Join daily perpetual futures and hourly coin prices into one table.

Sources, both on Hugging Face, read at a fixed revision:
- takashi-doyle/binance-futures-daily-every-coin (CC-BY-4.0), c2ceac7e: every USDT perpetual since
  November 2020, including 168 that have ended. Files daily_YYYY.parquet.
- attendantelectro/binance-spot-hourly-265 (CDLA-Sharing-1.0), 3e301c78: hourly coin prices of 265
  pairs, to September 2026. Files data/SYMBOL.parquet.

Usage: python scripts/build_funding.py FUTURES_DIR SPOT_DIR OUT.parquet FIRST_YEAR LAST_YEAR
"""

import sys
from pathlib import Path

import pandas as pd

# Stablecoins, gold and indices are not coins with a funding spell of their own.
NOT_COINS = {"USDCUSDT", "BUSDUSDT", "FDUSDUSDT", "TUSDUSDT", "BTCDOMUSDT", "DEFIUSDT",
             "PAXGUSDT", "XAUTUSDT", "BTCSTUSDT"}  # fmt: skip


def futures(folder: Path, first: int, last: int) -> pd.DataFrame:
    d = pd.concat(pd.read_parquet(folder / f"daily_{y}.parquet") for y in range(first, last + 1))
    d["date"] = pd.to_datetime(d["date"]).astype("datetime64[ns]")
    d = d[(d["hours"] == 24) & ~d["symbol"].isin(NOT_COINS)].sort_values(["symbol", "date"])
    # A hole of more than ten days means the ticker came back as a new contract.
    life = (d.groupby("symbol")["date"].diff().dt.days > 10).groupby(d["symbol"]).cumsum()
    d["symbol_life"] = d["symbol"] + life.map(lambda n: f"#{n}" if n else "")
    return d.rename(
        columns={"close": "perp", "funding_sum": "funding", "volume_usdt": "perp_volume"}
    )[["date", "symbol", "symbol_life", "perp", "funding", "perp_volume"]]


def coins(folder: Path, symbols: set[str], first: int, last: int) -> pd.DataFrame:
    rows = []
    for path in sorted(folder.glob("*.parquet")):
        if path.stem not in symbols:
            continue
        d = pd.read_parquet(path, columns=["open_time", "close", "quote_volume"])
        hour = pd.to_datetime(d["open_time"]).dt.tz_localize(None).astype("datetime64[ns]")
        d["date"] = hour.dt.normalize()
        close = d[hour.dt.hour == 23].set_index("date")["close"]  # the 23:00 bar ends at 00:00 UTC
        day = pd.DataFrame({"spot": close, "spot_volume": d.groupby("date")["quote_volume"].sum()})
        day = day[(day.index.year >= first) & (day.index.year <= last)].dropna()
        rows.append(day.reset_index().assign(symbol=path.stem))
    return pd.concat(rows)


if __name__ == "__main__":
    first, last = int(sys.argv[4]), int(sys.argv[5])
    perp = futures(Path(sys.argv[1]), first, last)
    spot = coins(Path(sys.argv[2]), set(perp["symbol"]), first, last)
    # Keep a day when either leg has no price, so that a gap can be handled and not hidden.
    table = perp[perp["symbol"].isin(set(spot["symbol"]))].merge(spot, "left", ["date", "symbol"])
    table = table.drop(columns="symbol").rename(columns={"symbol_life": "symbol"})
    table.sort_values(["date", "symbol"]).to_parquet(sys.argv[3], index=False)
    print(len(table), "rows,", table["symbol"].nunique(), "contracts")
