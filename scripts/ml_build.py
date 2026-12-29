"""Turn 15-minute bars of every Binance USDT perpetual into hourly tables.

Sources on Hugging Face, read at a fixed revision:
- rogerdehe/klines-binance, a72e372e: 15-minute futures bars since 2020, one file a contract, with
  contracts that have ended.
- takashi-doyle/binance-futures-daily-every-coin (CC-BY-4.0), c2ceac7e: funding paid each day.

Usage: python scripts/ml_build.py BARS_DIR DAILY_DIR OUT_DIR FIRST LAST     (LAST is not included)
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import pandas as pd

from crypto_ml.features import Bars, hourly

# Indices, metals and stablecoins.
NOT_COINS = {"BTCDOM", "DEFI", "USDC", "BUSD", "FDUSD", "TUSD", "PAXG", "XAUT", "BTCST", "FOOTBALL",
             "BLUEBIRD", "XAU", "XAG"}  # fmt: skip
FIELDS = [f for f in Bars.__dataclass_fields__ if f != "funding"]


def one(path: Path, first: str, last: str) -> tuple[str, pd.DataFrame] | None:
    coin = path.name.split("_USDT")[0]
    if coin in NOT_COINS:
        return None
    window = [
        ("date", ">=", pd.Timestamp(first, tz="UTC")),
        ("date", "<", pd.Timestamp(last, tz="UTC")),
    ]
    bars = pd.read_parquet(path, filters=window)
    if len(bars) < 96 * 20:
        return None
    return coin, hourly(bars.set_index(bars.pop("date").dt.tz_localize(None)))


def load(folder: Path) -> Bars:
    return Bars(**{f: pd.read_parquet(folder / f"{f}.parquet") for f in [*FIELDS, "funding"]})


if __name__ == "__main__":
    source, daily, out = map(Path, sys.argv[1:4])
    first, last = sys.argv[4:6]
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        work = pool.map(
            partial(one, first=first, last=last), sorted(source.glob("*.parquet")), chunksize=8
        )
        coins = dict(r for r in work if r)
    hours = pd.date_range(first, last, freq="h")[1:]
    years = range(pd.Timestamp(first).year, (pd.Timestamp(last) - pd.Timedelta(days=1)).year + 1)
    d = pd.concat([pd.read_parquet(daily / f"daily_{y}.parquet") for y in years], ignore_index=True)
    d["date"], d["coin"] = pd.to_datetime(d["date"]), d["symbol"].str.removesuffix("USDT")
    d = d[d["date"] < pd.Timestamp(last)]
    paid = d.pivot_table(index="date", columns="coin", values="funding_sum")
    # The daily source lists only crypto. Futures on shares, funds and metals are not in it.
    coins = {c: d for c, d in coins.items() if c in paid}
    paid[list(coins)].to_parquet(out / "funding.parquet")
    for field in FIELDS:
        table = pd.DataFrame({c: d[field] for c, d in coins.items()}).reindex(hours)
        table.to_parquet(out / f"{field}.parquet")
    print(len(coins), "coins,", len(hours), "hours")
