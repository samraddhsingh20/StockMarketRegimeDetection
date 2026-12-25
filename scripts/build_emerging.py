"""Build data/emerging_momentum_daily.csv from raw share prices of six countries.

Usage: python scripts/build_emerging.py RAW_DIR
RAW_DIR holds one folder per country with the unzipped Kaggle dataset named in data/README.md.
"""

import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from regime_detection.experiment import ROOT
from regime_detection.momentum import cross_momentum

TOP = 100  # most traded shares each day, by median value traded over the previous 250 days
MIN_SHARES = 50
MISPRINT = 0.35  # larger daily moves are unadjusted splits or errors, and are set to zero
COLUMNS = ["date", "share", "close", "volume"]


def read_many(paths: list[Path], read: Callable[[Path], pd.DataFrame]) -> pd.DataFrame:
    with ThreadPoolExecutor(4) as workers:
        return pd.concat(list(workers.map(read, paths)))[COLUMNS]


def india(raw: Path) -> pd.DataFrame:
    def read(p: Path) -> pd.DataFrame:
        d = pd.read_csv(p, usecols=["Date", "Symbol", "Series", "Close", "Volume"])
        d = d[d["Series"].isin(["EQ", "BE"])].drop(columns="Series")
        return d.set_axis(COLUMNS, axis=1)

    return read_many(sorted((raw / "Datasets/SCRIP").glob("*.csv")), read)


def taiwan(raw: Path) -> pd.DataFrame:
    def read(p: Path) -> pd.DataFrame:
        d = pd.read_csv(p, usecols=["Date", "Adj Close", "Volume"])
        d = d.rename(columns={"Date": "date", "Adj Close": "close", "Volume": "volume"})
        return d.assign(share=p.stem)

    shares = [p for p in (raw / "data").glob("*.csv") if len(p.stem) == 4 and p.stem[0] != "0"]
    return read_many(sorted(shares), read)


def indonesia(raw: Path) -> pd.DataFrame:
    d = pd.read_csv(raw / "stocks.csv", usecols=["datetime", "symbol", "close", "volume"])
    return d.set_axis(COLUMNS, axis=1).assign(date=d["datetime"].str[:10])


def saudi(raw: Path) -> pd.DataFrame:
    def read(p: Path) -> pd.DataFrame:
        d = pd.read_csv(p, skipinitialspace=True, thousands=",")
        d.columns = [c.strip().lower() for c in d.columns]
        d = d.rename(columns={"volume_traded": "volume"})
        return d.assign(share=p.stem)[COLUMNS]

    lists = [p for p in raw.glob("*.csv") if p.open().readline().startswith("symbol")]
    return read_many(sorted(set(raw.glob("*.csv")) - set(lists)), read)


def poland(raw: Path) -> pd.DataFrame:
    names = ["TRADING_DATE", "INSTRUMENT", "CLOSE_VAL_PLN", "VOLUME"]
    d = pd.read_csv(raw / "GPW_On_Balance_Volume.csv", usecols=names)
    return d[names].set_axis(COLUMNS, axis=1)


def brazil(raw: Path) -> pd.DataFrame:
    names = ["CODBDI", "CODNEG", "DATE", "TPMERC", "PREULT", "FATCOT", "VOLTOT"]
    d = pd.read_csv(raw / "BOVESPA.csv", usecols=names)
    d = d[(d["CODBDI"] == 2) & (d["TPMERC"] == 10)]  # standard lots, cash market
    close = d["PREULT"] / d["FATCOT"]
    return pd.DataFrame(
        {
            "date": d["DATE"].astype(str),
            "share": d["CODNEG"],
            "close": close,
            "volume": d["VOLTOT"] / close.where(close > 0),
        }
    )


COUNTRIES = {f.__name__: f for f in (india, taiwan, indonesia, saudi, poland, brazil)}


def panel(prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean daily returns, and which shares are liquid enough to be ranked each day."""
    d = prices.assign(date=pd.to_datetime(prices["date"]))
    d = d[(d["close"] > 0) & d["volume"].notna()].drop_duplicates(["date", "share"], keep="last")
    close = d.pivot(index="date", columns="share", values="close").sort_index()
    value = d.assign(v=d["close"] * d["volume"]).pivot(index="date", columns="share", values="v")
    # Drop days on which few shares have a price: holidays and stray records.
    count = close.notna().sum(axis=1)
    close = close[count >= 0.3 * count.rolling(60, min_periods=1).median()]
    traded = value.reindex_like(close).fillna(0).rolling(250, min_periods=200).median()
    traded = traded.where(traded > 0)
    eligible = traded.rank(axis=1, ascending=False) <= TOP
    eligible = eligible & (eligible.sum(axis=1) >= MIN_SHARES).to_numpy()[:, None]
    returns = close.ffill(limit=5).pct_change(fill_method=None)
    returns = returns.mask(returns.abs() > MISPRINT, 0.0)
    gap = close.index.to_series().diff().dt.days > 15
    returns[gap] = np.nan
    return returns, eligible


def factor(returns: pd.DataFrame, eligible: pd.DataFrame) -> pd.DataFrame:
    out = cross_momentum(returns, eligible)
    invested = eligible.any(axis=1).shift(1, fill_value=False).loc[out.index]
    return out[invested & (out["momentum"] != 0)]


def main() -> None:
    raw = Path(sys.argv[1])
    columns = {}
    for name, read in COUNTRIES.items():
        f = factor(*panel(read(raw / name)))
        columns |= {f"{name}_momentum": f["momentum"], f"{name}_market": f["market"]}
        print(name, f.index[0].date(), f.index[-1].date(), len(f), flush=True)
    table = pd.DataFrame(columns).sort_index()
    table.index.name = "date"
    table.round(6).to_csv(ROOT / "data/emerging_momentum_daily.csv")


if __name__ == "__main__":
    main()
