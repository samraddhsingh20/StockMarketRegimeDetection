"""One table of daily crypto prices: coin prices to 2020, perpetual futures from 2021.

The sources are those of scripts/build_funding.py. Before 2021 futures data is missing, so coin
prices stand in and funding is set to 3 basis points a day, the exchange's default rate. That part
is used for development and for fitting only. From 2021 every contract is included, also those that
ended, and nothing depends on a coin price existing.

Usage: python scripts/build_crypto.py FUTURES_DIR SPOT_DIR OUT.parquet LAST_YEAR
"""

import sys
from pathlib import Path

import pandas as pd
from build_funding import NOT_COINS, coins, futures

SWITCH = pd.Timestamp("2021-01-01")
MONEY = {"PAXUSDT", "USDPUSDT", "EURUSDT", "GBPUSDT", "AUDUSDT", "USDSUSDT", "DAIUSDT"}

if __name__ == "__main__":
    last = int(sys.argv[4])
    perp = futures(Path(sys.argv[1]), 2020, last)
    names = {p.stem for p in Path(sys.argv[2]).glob("*.parquet")} - NOT_COINS - MONEY
    spot = coins(Path(sys.argv[2]), names, 2017, 2020)
    old = pd.DataFrame({"date": spot["date"], "coin": spot["symbol"], "close": spot["spot"],
                        "volume": spot["spot_volume"], "funding": 0.0003})  # fmt: skip
    new = pd.DataFrame({"date": perp["date"], "coin": perp["symbol_life"], "close": perp["perp"],
                        "volume": perp["perp_volume"], "funding": perp["funding"]})  # fmt: skip
    # The 1000X contracts are quoted per thousand coins, so a coin's two names never overlap.
    table = pd.concat([old[(old["date"] >= "2017-10-01") & (old["date"] < SWITCH)],
                       new[new["date"] >= SWITCH]])  # fmt: skip
    # Join the two sources on the first futures day without inventing a return.
    seam = new[new["date"] == SWITCH - pd.Timedelta(days=1)].set_index("coin")["close"]
    held = old[old["date"] == SWITCH - pd.Timedelta(days=1)].set_index("coin")["close"]
    ratio = (seam / held).dropna()
    early = table["date"] < SWITCH
    table.loc[early, "close"] *= table.loc[early, "coin"].map(ratio).fillna(1.0)
    table.sort_values(["date", "coin"]).to_parquet(sys.argv[3], index=False)
    print(len(table), "rows,", table["coin"].nunique(), "contracts, to", table["date"].max().date())
