"""Features from 15-minute bars. Everything in a row was known at that row's hour.

`Bars` holds hourly tables, hours by coins. A row is labelled with the time its hour ended, UTC.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

HOURS = 24 * 30  # longest look-back, also the history a coin needs before it can be traded
UNIVERSE = 100  # coins, by median daily volume over the past 30 days
STEP = 4  # hours between decisions
RETURN_HOURS = (1, 2, 4, 8, 12, 24, 48, 72, 168, 336, 720)
RANGE_HOURS = (12, 24, 72, 168, 720)
FLOW_HOURS = (4, 24, 168)


@dataclass(frozen=True)
class Bars:
    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    dollars: pd.DataFrame  # traded in the hour
    variance: pd.DataFrame  # sum of the squared 15-minute returns
    signed: pd.DataFrame  # dollars in rising 15-minute bars minus dollars in falling ones
    funding: pd.DataFrame  # days by coins: funding paid by longs in each UTC day

    def between(self, start, end) -> "Bars":
        return Bars(**{k: v.loc[start:end] for k, v in vars(self).items()})


def hourly(bars: pd.DataFrame) -> pd.DataFrame:
    """One coin's 15-minute open, high, low, close and volume to hours. Broken hours are dropped."""
    bars = bars[~bars.index.duplicated()].sort_index()
    move = np.log(bars["close"]).diff()
    quarter = pd.Timedelta("15min")
    move[bars.index.to_series().diff() != quarter] = np.nan
    dollars = bars["volume"] * bars["close"]
    parts = pd.DataFrame({
        "open": bars["open"], "high": bars["high"], "low": bars["low"], "close": bars["close"],
        "dollars": dollars, "variance": move**2, "count": 1.0,
        "signed": np.sign(bars["close"] - bars["open"]) * dollars,
    })  # fmt: skip
    how = {"open": "first", "high": "max", "low": "min", "close": "last", "dollars": "sum",
           "variance": "sum", "count": "sum", "signed": "sum"}  # fmt: skip
    out = parts.groupby((bars.index + quarter).ceil("h")).agg(how)
    return out[out["count"] == 4].drop(columns="count")


@dataclass(frozen=True)
class Panel:
    """One row per coin and decision time, plus the tables the portfolio needs."""

    x: pd.DataFrame
    time: np.ndarray  # row number in `times` for each row of x
    coin: np.ndarray
    times: pd.DatetimeIndex
    coins: pd.Index
    tradable: np.ndarray
    volatility: np.ndarray  # daily, from the past week
    beta: np.ndarray
    rank: np.ndarray  # 1 is the most traded coin

    def table(self, values: np.ndarray) -> np.ndarray:
        out = np.full(self.tradable.shape, np.nan)
        out[self.time, self.coin] = values
        return out


def panel(bars: Bars, step: int = STEP, size: int = UNIVERSE) -> Panel:
    c, q = bars.close, bars.dollars
    hours = c.index

    def mean(x, w, need=0.8):
        return x.rolling(w, min_periods=max(1, int(w * need))).mean()

    def total(x, w, need=0.8):
        return x.rolling(w, min_periods=max(1, int(w * need))).sum()

    month = 480 / 720
    daily = q.rolling(24, min_periods=20).sum()
    volume = daily.rolling(HOURS, min_periods=480).median()
    rank = volume.where(c.notna()).rank(axis=1, ascending=False)
    del daily
    age = c.notna().cumsum()
    tradable = (rank <= size) & (age >= HOURS)
    # Coins that never make the list affect nothing below. Dropping them saves memory.
    ever = c.columns[(tradable.any() | (c.columns == "BTC")).to_numpy()]
    bars = Bars(**{k: v.reindex(columns=ever) for k, v in vars(bars).items()})
    c, q = bars.close, bars.dollars
    volume, rank, age, tradable = volume[ever], rank[ever], age[ever], tradable[ever]
    log = np.log(c)
    r = log.diff().clip(-0.5, 0.5)

    vol_day = np.sqrt(mean(bars.variance, 24, 20 / 24) * 24)
    vol_week = np.sqrt(mean(bars.variance, 168, 120 / 168) * 24)
    vol_month = np.sqrt(mean(bars.variance, HOURS, month) * 24)
    market = r.where(tradable).mean(axis=1)
    market_mean = market.rolling(HOURS, min_periods=480).mean()
    covariance = mean(r.mul(market, axis=0), HOURS, month) - mean(r, HOURS, month).mul(
        market_mean, axis=0
    )
    beta = covariance.div(market.rolling(HOURS, min_periods=480).var(), axis=0).clip(0, 3)
    own = r - beta.shift(1).mul(market, axis=0)  # the part of a move that is the coin's own

    rows = np.flatnonzero(hours.hour % step == 0)
    rows = rows[rows >= HOURS] if len(rows) and len(hours) > HOURS else rows[-1:]
    f = {}

    def keep(name, x):
        f[name] = x.iloc[rows].to_numpy(dtype="float32")

    for w in RETURN_HOURS:
        scale = vol_week * np.sqrt(w / 24)
        keep(f"return_{w}h", (log - log.shift(w)) / scale)
        keep(f"own_{w}h", total(own, w) / scale)
    for w in RANGE_HOURS:
        need = int(w * 0.8)
        top = bars.high.rolling(w, min_periods=need).max()
        bottom = bars.low.rolling(w, min_periods=need).min()
        keep(f"range_{w}h", (c - bottom) / (top - bottom))
    for w in FLOW_HOURS:
        traded = total(q, w)
        keep(f"vwap_{w}h", np.log(c * traded / total(c * q, w)) / (vol_week * np.sqrt(w / 24)))
        keep(f"flow_{w}h", total(bars.signed, w) / traded)
        keep(f"volume_{w}h", np.log(mean(q, w) / (volume / 24) + 1e-3))
    keep("vol_day_to_week", np.log(vol_day / vol_week))
    keep("vol_week_to_month", np.log(vol_week / vol_month))
    keep("vol_month", np.log(vol_month))
    keep("beta", beta)
    keep("size", np.log(volume))
    keep("illiquidity", np.log(mean(r.abs() / q.clip(lower=1), 168, 120 / 168) * volume))
    keep("skew", r.rolling(168, min_periods=120).skew())
    keep("best_hour", r.rolling(24, min_periods=20).max() / vol_week)
    keep("worst_hour", r.rolling(24, min_periods=20).min() / vol_week)
    keep("reversal", mean(r * r.shift(1), 168, 120 / 168) / mean(r**2, 168, 120 / 168))
    # The move in the same four hours of each of the past seven days.
    four = r.rolling(4).sum()
    added, count = 0.0, 0.0
    for day in range(1, 8):
        seen = four.shift(24 * day - 4)
        added, count = added + seen.fillna(0), count + seen.notna()
    keep("same_hours", added / count.where(count > 0) / vol_week)
    del four, seen, added, count
    keep("age", np.log(age.where(age > 0)))
    times = hours[rows]
    yesterday = times.normalize() - pd.Timedelta(days=1)  # the last complete UTC day
    funding = bars.funding.reindex(columns=c.columns) * 1e4
    f["funding_1d"] = funding.reindex(yesterday).to_numpy("float32")
    f["funding_7d"] = (
        funding.rolling(7, min_periods=4).mean().reindex(yesterday).to_numpy("float32")
    )

    held = tradable.iloc[rows].to_numpy()
    time, coin = np.nonzero(held)
    x = pd.DataFrame({k: v[time, coin] for k, v in f.items()})
    ranks = x.groupby(time).rank(pct=True).astype("float32") - 0.5
    x = pd.concat([x, ranks.add_suffix("_rank")], axis=1)
    state = {
        "market_4h": market.rolling(4).sum(), "market_24h": market.rolling(24).sum(),
        "market_7d": market.rolling(168).sum(), "market_vol": market.rolling(168).std(),
        "bitcoin_24h": r["BTC"].rolling(24).sum(),
        "spread_of_coins": r.rolling(24).sum().where(tradable).std(axis=1),
        "hour": pd.Series(hours.hour, hours), "weekday": pd.Series(hours.day_of_week, hours),
    }  # fmt: skip
    for name, s in state.items():
        x[name] = s.to_numpy()[rows][time].astype("float32")
    return Panel(x, time, coin, times, c.columns, held, vol_week.iloc[rows].to_numpy(),
                 beta.iloc[rows].to_numpy(), rank.iloc[rows].to_numpy())  # fmt: skip
