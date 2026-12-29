"""Join Binance and Hyperliquid perpetual futures into one daily table.

Sources, all on Hugging Face, read at a fixed revision:
- takashi-doyle/binance-futures-daily-every-coin (CC-BY-4.0), c2ceac7e: Binance perpetuals.
- attendantelectro/binance-spot-hourly-265 (CDLA-Sharing-1.0), 3e301c78: coin prices.
- ironflow/hyperliquid-funding (CC-BY-NC-4.0), a3895200: every hourly funding rate and premium.
- ironflow/hyperliquid-candles-1h (CC-BY-NC-4.0), 3a9af1a0: traded prices from May 2025.

Hyperliquid's own traded prices are public only from May 2025. Before that its price is rebuilt as
the coin price times one plus the premium Hyperliquid published at the same hour, which is how that
premium is defined. Coins with no Binance coin price are left out until June 2025. The two series
are joined on 31 May 2025 by scaling, so the change of source is not a profit or a loss.

Usage: python scripts/build_gaps.py FUTURES SPOT HL_FUNDING HL_CANDLES OUT.parquet FIRST LAST
"""

import sys
from pathlib import Path

import pandas as pd

NOT_COINS = {"USDC", "BUSD", "FDUSD", "TUSD", "BTCDOM", "DEFI", "PAXG", "XAUT", "BTCST"}
SWITCH = pd.Timestamp("2025-05-31")
SAME = 0.05  # one ticker can be two coins: traded prices must agree this closely, in the median


def short(symbol: str) -> str:
    """Binance's 1000PEPEUSDT is Hyperliquid's kPEPE."""
    name = symbol.removesuffix("USDT")
    return "k" + name[4:] if name.startswith("1000") else name


def months(folder: Path, first: str, last: str) -> pd.DataFrame:
    files = [f for f in sorted(folder.glob("*.parquet")) if first[:7] <= f.stem[-7:] <= last[:7]]
    if not files:
        return pd.DataFrame()
    d = pd.concat(pd.read_parquet(f) for f in files)
    d = d[d["dex"].fillna("") == ""].copy()
    d["time"] = pd.to_datetime(d["timestamp"]).dt.tz_localize(None).astype("datetime64[ns]")
    return d


def main(argv: list[str]) -> None:
    futures, spot, funding, candles = (Path(a) for a in argv[1:5])
    out, first, last = argv[5:8]
    years = range(int(first[:4]), int(last[:4]) + 1)
    files = [futures / f"daily_{y}.parquet" for y in years]
    b = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    b = b[b["hours"] == 24].assign(coin=b["symbol"].map(short))
    b["date"] = pd.to_datetime(b["date"]).astype("datetime64[ns]")
    b = b[~b["coin"].isin(NOT_COINS)].set_index(["date", "coin"])
    b = b[["close", "funding_sum", "volume_usdt"]].set_axis(
        ["binance", "binance_funding", "volume"], axis=1)  # fmt: skip

    h = months(funding, first, last)
    # A payment at 00:00 belongs to the day that has just ended. Stamps are a little late.
    h["date"] = (h["time"] - pd.Timedelta(minutes=1)).dt.normalize()
    day = h.sort_values("time").groupby(["date", "coin"]).agg(
        hyper_funding=("funding_rate", "sum"), payments=("funding_rate", "size"),
        premium=("premium", "last"))  # fmt: skip
    hourly_from = pd.Timestamp("2023-06-09")  # funding was paid every eight hours before this
    enough = (day["payments"] >= 20) | (day.index.get_level_values(0) < hourly_from)
    day = day[enough].drop(columns="payments")

    prices = {}
    for coin in day.index.get_level_values(1).unique():
        kilo = coin[0] == "k" and coin[1:].isupper()
        path = spot / f"{coin[1:] if kilo else coin}USDT.parquet"
        if path.exists():
            s = pd.read_parquet(path, columns=["open_time", "close"])
            t = pd.to_datetime(s["open_time"]).dt.tz_localize(None).astype("datetime64[ns]")
            s = s[t.dt.hour == 23].set_index(t[t.dt.hour == 23].dt.normalize())["close"]
            prices[coin] = s * (1000 if kilo else 1)
    coin_price = pd.DataFrame(prices).rename_axis("date").rename_axis("coin", axis=1).stack()
    table = b.join(day, how="inner").join(coin_price.rename("coin_price"))
    table["rebuilt"] = table["coin_price"] * (1 + table["premium"].clip(-0.05, 0.05))

    c = months(candles, first, last)
    if len(c):
        c["date"] = c["time"].dt.normalize()
        c["dollars"] = c["close"] * c["volume"]
        traded = c[c["time"].dt.hour == 23].set_index(["date", "coin"])["close"].rename("traded")
        size = c.groupby(["date", "coin"])["dollars"].sum().rename("hyper_volume")
        table = table.join(traded).join(size)
        off = (table["traded"] / table["binance"] - 1).abs().groupby("coin").median()
        wrong = set(off[off > SAME].index)
        print("different coins under one ticker, removed:", sorted(wrong))
        table = table[~table.index.get_level_values(1).isin(wrong)]
        dates = table.index.get_level_values(0)
        at = table[dates == SWITCH].droplevel(0)
        scale = table.index.get_level_values(1).map((at["traded"] / at["rebuilt"]).to_dict())
        table["hyper"] = (table["rebuilt"] * pd.Series(scale, table.index).fillna(1.0)).where(
            dates < SWITCH, table["traded"])  # fmt: skip
    else:
        table["hyper"], table["hyper_volume"] = table["rebuilt"], float("nan")
    table = table.loc[first:last].reset_index()
    table = table[["date", "coin", "binance", "hyper", "binance_funding", "hyper_funding", "volume",
                   "hyper_volume", "coin_price", "premium"]]  # fmt: skip
    table.to_parquet(out, index=False)
    print(len(table), "rows,", table["coin"].nunique(), "coins,", first, "to", last)


if __name__ == "__main__":
    main(sys.argv)
