"""Live inputs: Hyperliquid's public prices turned into the features the model was trained on."""

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from regime_detection.crypto.feed import FeedError, Hyperliquid

from .features import STEP, UNIVERSE, Bars, Panel, hourly, panel

HOUR_DAYS, QUARTER_DAYS = 125, 45  # history the features need of hourly and of 15-minute bars
SHORTLIST = 130  # coins downloaded, picked by volume in the past 24 hours
MIN_READY = 60  # fewer usable coins than this means the data is broken
WEIGHT_A_MINUTE = 1000  # the exchange allows 1,200
LENGTH = {"1h": pd.Timedelta(hours=1), "15m": pd.Timedelta(minutes=15)}
NOT_COINS = {"PAXG", "XAUT", "USDC"}
FIELDS = ["open", "high", "low", "close", "volume"]


def binance_name(coin: str) -> str:
    """Hyperliquid's kPEPE is 1000PEPE in the training data."""
    return "1000" + coin[1:] if coin[0] == "k" and coin[1:].isupper() else coin


class Feed(Hyperliquid):
    """Keeps every bar it has seen in a folder, so that later runs only ask for what is new."""

    def __init__(self, cache: Path, pause: float = 1.0):
        super().__init__(pause=pause)
        self.cache = cache
        cache.mkdir(parents=True, exist_ok=True)

    def bars(self, coin: str, interval: str, start: pd.Timestamp, end: pd.Timestamp):
        """Finished bars from `start` to `end`, by the time they open."""
        path = self.cache / f"{coin}_{interval}.parquet"
        old = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=FIELDS, dtype=float)
        since = start if old.empty else max(start, old.index[-1] + LENGTH[interval])
        if since < end:
            window = {
                "coin": coin,
                "interval": interval,
                "startTime": ms(since),
                "endTime": ms(end),
            }
            rows = self.ask(type="candleSnapshot", req=window)
            if self.pause:
                time.sleep((20 + len(rows) / 60) / WEIGHT_A_MINUTE * 60)
            done = [r for r in rows if ms(since) <= int(r["t"]) and int(r["T"]) < ms(end)]
            index = pd.DatetimeIndex(pd.to_datetime([int(r["t"]) for r in done], unit="ms"))
            new = pd.DataFrame({f: [float(r[f[0]]) for r in done] for f in FIELDS}, index)
            new.index = new.index.astype("datetime64[ns]")
            old = new if old.empty else pd.concat([old, new])
            old = old[~old.index.duplicated(keep="last")].loc[start:]
            old.to_parquet(path)
        return old

    def paid(self, coin: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
        path = self.cache / f"{coin}_funding.parquet"
        old = pd.read_parquet(path)["rate"] if path.exists() else pd.Series(dtype=float)
        since = start if old.empty else max(start, old.index[-1] + pd.Timedelta(seconds=1))
        new = self.funding(coin, ms(since), ms(end))
        if self.pause:
            time.sleep((20 + len(new) / 20) / WEIGHT_A_MINUTE * 60)
        new.index = new.index.astype("datetime64[ns]")
        both = new if old.empty else pd.concat([old, new])
        both = both.loc[start:]
        both.rename("rate").to_frame().to_parquet(path)
        return both

    def market(self, at: pd.Timestamp, keep: set[str]) -> tuple[Bars, pd.DataFrame]:
        """Hourly tables up to `at` for the busiest coins and those already held."""
        listed = self.coins()
        listed = listed[~listed.index.isin(NOT_COINS)]
        chosen = set(listed["volume"].nlargest(SHORTLIST).index) | (keep & set(listed.index))
        first, recent = at - pd.Timedelta(days=HOUR_DAYS), at - pd.Timedelta(days=QUARTER_DAYS)
        tables, funding = {}, {}
        for coin in sorted(chosen):
            hours = self.bars(coin, "1h", first, at)
            quarters = whole(self.bars(coin, "15m", recent, at), "15m", at)
            if hours.empty or quarters.empty:
                continue
            tables[coin] = join(whole(hours, "1h", at), hourly(quarters))
            rate = self.paid(coin, at.normalize() - pd.Timedelta(days=9), at)
            # A payment stamped 00:00 belongs to the day that has just ended.
            funding[coin] = rate.groupby((rate.index - pd.Timedelta(minutes=1)).normalize()).sum()
        index = pd.date_range(first + LENGTH["1h"], at, freq="h")
        fields = ["open", "high", "low", "close", "dollars", "variance", "signed"]
        frames = {
            f: pd.DataFrame({c: t[f] for c, t in tables.items()}).reindex(index) for f in fields
        }
        return Bars(**frames, funding=pd.DataFrame(funding).sort_index()), listed


def ms(t: pd.Timestamp) -> int:
    return int(t.value // 1_000_000)


def whole(bars: pd.DataFrame, interval: str, end: pd.Timestamp) -> pd.DataFrame:
    """The exchange leaves out bars with no trades. They are put back, flat and with no volume."""
    if bars.empty:
        return bars
    grid = pd.date_range(bars.index[0], end - LENGTH[interval], freq=LENGTH[interval])
    out = bars.reindex(grid)
    close = out["close"].ffill()
    return out.assign(close=close, volume=out["volume"].fillna(0.0),
                      **{f: out[f].fillna(close) for f in ("open", "high", "low")})  # fmt: skip


def join(hours: pd.DataFrame, fine: pd.DataFrame) -> pd.DataFrame:
    """Hourly bars, with the columns that need 15-minute bars where those exist."""
    out = hours.assign(dollars=hours["volume"] * hours["close"]).drop(columns="volume")
    out.index = out.index + LENGTH["1h"]  # rows are labelled with the time the hour ended
    out = out.reindex(out.index.union(fine.index))
    for name in ("open", "high", "low", "close", "dollars"):
        out[name] = fine[name].reindex(out.index).fillna(out[name])
    return out.assign(variance=fine["variance"], signed=fine["signed"])


class LiveModel:
    def __init__(self, folder: Path):
        self.files = sorted(folder.glob("trees_*.txt"))
        self.boosters = [lgb.Booster(model_file=str(f)) for f in self.files]
        self.facts = json.loads((folder / "live.json").read_text())
        if self.boosters[0].feature_name() != self.facts["columns"]:
            raise ValueError("the saved model and its column list disagree")

    def inputs(self, p: Panel) -> pd.DataFrame:
        """Two features are not comparable between exchanges and are put on the training scale."""
        x = p.x.copy()
        sizes = self.facts["size_by_rank"]
        rank = p.rank[p.time, p.coin].astype(int)
        x["size"] = [sizes[str(min(r, len(sizes)))] for r in rank]
        listed = self.facts["listed"]
        first = pd.to_datetime([listed.get(binance_name(c)) for c in p.coins[p.coin]])
        hours = (p.times[p.time] - first) / pd.Timedelta(hours=1)
        x["age"] = np.where(first.isna(), x["age"], np.log(np.maximum(hours, 720)))
        x["age_rank"] = x["age"].groupby(p.time).rank(pct=True) - 0.5
        return x[self.facts["columns"]].astype("float32")

    def forecast(self, bars: Bars) -> tuple[np.ndarray, Panel]:
        """A table of forecasts, decision times by coins."""
        p = panel(bars, STEP, UNIVERSE)
        x = self.inputs(p)
        return p.table(np.mean([b.predict(x) for b in self.boosters], axis=0)), p


def check(bars: Bars, p: Panel, at: pd.Timestamp) -> None:
    """Refuse to trade on stale, thin or impossible data."""
    if p.times[-1] != at:
        raise FeedError(f"the last decision time is {p.times[-1]}, expected {at}")
    if (ready := int(p.tradable[-1].sum())) < MIN_READY:
        raise FeedError(f"only {ready} usable coins")
    if (bars.close <= 0).any().any():
        raise FeedError("a price is zero or negative")
    if bars.funding.index.max() < at.normalize() - pd.Timedelta(days=1):
        raise FeedError("funding is out of date")
