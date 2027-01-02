"""The hourly strategy: inputs from the C++ engine, forecasts 8 and 24 hours ahead, small trees.

The engine that trades also makes the training data, so a model never sees inputs computed in two
different ways. The engine's inputs are tested against the research code in `features.py`.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import portfolio as pf
from .features import HOURS, UNIVERSE, Bars, Panel
from .model import EMBARGO, REFIT_MONTHS, SETTINGS, execution_price, funding_paid, labels
from .native import QuickEngine

HORIZONS = (8, 24)  # hours
SEEDS = (1, 2)
TREES = 300  # for each horizon and seed
SMALL = {"num_leaves": 16, "max_depth": 4, "learning_rate": 0.08}  # what the fast engine can run
BINS = 63  # thresholds an input may have, shared by all the trees
SAMPLE = 1 / 3  # of the hours are used for training, because neighbours are nearly the same
SPREAD = 0.055  # each horizon's forecasts are scaled to this spread between coins
RECENT = 90 * 24  # hours over which the spread is measured


def collect(bars: Bars, universe: int = UNIVERSE, facts: dict | None = None) -> Panel:
    """Every hour's inputs, as the engine sees them when that hour ends. `facts` puts another
    exchange's coins on the training data's scale."""
    engine, times = QuickEngine(bars.close.columns, universe), bars.close.index
    n = len(engine.coins)
    if facts is not None:
        engine.live_scale(facts)
    x = np.empty((max(len(times) - HOURS + 1, 0) * universe, len(engine.columns)), np.float32)
    time, coins = np.empty(len(x), np.int32), np.empty(len(x), np.int32)
    volatility, beta, rank = (np.full((len(times), n), np.nan) for _ in range(3))
    tradable, done = np.zeros((len(times), n), bool), 0
    for t, (coin, inputs, _, risk, beta[t], rank[t]) in enumerate(engine.hours(bars)):
        rows = slice(done, done + len(coin))
        x[rows], time[rows], coins[rows] = inputs, t, coin
        tradable[t, coin], volatility[t, coin] = True, risk
        done = rows.stop
    frame = pd.DataFrame(x[:done], columns=engine.columns, copy=False)
    return Panel(frame, time[:done], coins[:done], times, engine.coins, tradable,
                 volatility, beta, rank)  # fmt: skip


@dataclass
class Model:
    boosters: list[lgb.Booster]
    weights: list[float]

    def predict(self, x) -> np.ndarray:
        return sum(w * b.predict(x) for w, b in zip(self.weights, self.boosters, strict=True))

    @staticmethod
    def files(folder: Path, name: str) -> list[Path]:
        return [folder / f"{name}_{i}.txt" for i in range(len(HORIZONS) * len(SEEDS))]

    def save(self, folder: Path, name: str) -> None:
        for path, booster in zip(self.files(folder, name), self.boosters, strict=True):
            booster.save_model(path)
        (folder / f"{name}.json").write_text(json.dumps(self.weights))

    @classmethod
    def load(cls, folder: Path, name: str) -> "Model":
        boosters = [lgb.Booster(model_file=str(f)) for f in cls.files(folder, name)]
        return cls(boosters, json.loads((folder / f"{name}.json").read_text()))


def fit(p: Panel, targets: dict[int, np.ndarray], date: pd.Timestamp) -> Model:
    """Trees for each horizon, from rows whose label had ended well before `date`."""
    x, names, shared = p.x.to_numpy(), list(p.x.columns), None
    model = Model([], [])
    for horizon, y in targets.items():
        last = p.times.searchsorted(date - pd.Timedelta(hours=horizon + EMBARGO))
        end = np.searchsorted(p.time, last)
        known = np.isfinite(y[:end])
        for seed in SEEDS:
            chosen = np.random.default_rng([seed, horizon]).random(len(p.times)) < SAMPLE
            rows = np.flatnonzero(known & chosen[p.time[:end]])
            data = lgb.Dataset(x[rows], y[rows], feature_name=names, reference=shared,
                               params={"max_bin": BINS})  # fmt: skip
            shared = shared or data
            booster = lgb.train(SETTINGS | SMALL | {"seed": seed}, data, TREES)
            recent = slice(np.searchsorted(p.time, last - RECENT), end)
            spread = pd.Series(booster.predict(x[recent])).groupby(p.time[recent]).std().mean()
            model.boosters.append(booster)
            model.weights.append(float(SPREAD / spread / len(HORIZONS) / len(SEEDS)))
    return model


def walk_forward(p: Panel, bars: Bars, first: str, last: str, folder: Path):
    """Refits every quarter. Gives the forecasts, and each date's model files and weights. A model
    that is already in the folder is not fitted again."""
    folder.mkdir(parents=True, exist_ok=True)
    targets, out, files, weights = {}, np.full(len(p.x), np.nan), {}, {}
    for date in pd.date_range(first, last, freq=f"{REFIT_MONTHS}MS"):
        name = f"{date:%Y-%m-%d}"
        if not (folder / f"{name}.json").exists():
            targets = targets or {h: labels(p, bars, h) for h in HORIZONS}
            fit(p, targets, date).save(folder, name)
        model = Model.load(folder, name)
        files[name], weights[name] = Model.files(folder, name), model.weights
        a, b = (np.searchsorted(p.time, p.times.searchsorted(d))
                for d in (date, date + pd.DateOffset(months=REFIT_MONTHS)))  # fmt: skip
        if b > a:
            out[a:b] = model.predict(p.x.iloc[a:b])
        print(name, [round(w, 3) for w in model.weights], flush=True)
    return out, files, weights


@dataclass
class Book:
    """What is held: units of each coin for one unit of capital, and the last price of each."""

    units: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    price: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))


def positions(held: np.ndarray, signal: np.ndarray, p: Panel, t: int, cost: np.ndarray):
    """The problem of `pf.optimal_positions` with a surer search for the two prices: Newton's
    direction, then the distance at which net dollars and beta have no more to gain along it."""
    vol, beta = p.volatility[t], np.nan_to_num(p.beta[t], nan=1.0)
    ok = p.tradable[t] & np.isfinite(signal) & (np.nan_to_num(vol) > 0.002)
    out = held * 0.5  # coins that left the universe are sold off in halves
    if ok.sum() < pf.MIN_COINS:
        return out
    vol, old = np.clip(vol[ok], *pf.VOL_LIMITS), held[ok]
    profit, risk = (signal[ok] - signal[ok].mean()) * vol, pf.RISK_AVERSION * vol**2
    limits = np.column_stack([np.ones(ok.sum()), beta[ok]])
    others = np.array([out[~ok].sum(), out[~ok] @ beta[~ok]])
    stay = pf.TRADE_PENALTY * cost[ok] / risk
    ridge = np.eye(2) * 0.002 * len(old) / risk.mean()
    tries = 0

    def nets(prices):
        nonlocal tries
        tries += 1
        best = (profit - limits @ prices) / risk
        new = np.clip(np.clip(old, best - stay, best + stay), -pf.CAP, pf.CAP)
        free = (new != old) & (np.abs(new) < pf.CAP)
        slope = (limits[free] / risk[free, None]).T @ limits[free] + ridge
        return new, limits.T @ new + others, slope

    prices = np.zeros(2)
    new, net, slope = nets(prices)
    while np.abs(net).max() >= 1e-4 and tries < 100:
        way = np.linalg.solve(slope, net)
        start = net @ way
        low, high, at_low, at_high, step, side = 0.0, 0.0, start, 0.0, 1.0, 0
        while True:
            new, net, slope = nets(prices + step * way)
            here = net @ way
            if abs(here) <= 0.5 * start or np.abs(net).max() < 1e-4 or tries >= 100:
                break
            if here > 0:
                low, at_low = step, here
                if high == 0:
                    step *= 2
                    continue
                at_high *= 0.5 if side == 1 else 1
                side = 1
            else:
                high, at_high = step, here
                at_low *= 0.5 if side == -1 else 1
                side = -1
            step = low + (high - low) * at_low / (at_low - at_high)
        prices = prices + step * way
    out[ok] = new * min(1.0, pf.GROSS / max(np.abs(new).sum(), 1e-12))
    return out


def backtest(forecast: np.ndarray, p: Panel, bars: Bars, start, stop,
             cost: np.ndarray | None = None, lag: int = 0,
             book: Book | None = None, price: pd.DataFrame | None = None,
             impact: np.ndarray | None = None) -> pd.DataFrame:  # fmt: skip
    """Profit in each hour. Orders are sized from the close at the decision, and trade at the
    average price of the next hour, or at another `price` when one is given. `stop` is the first
    hour without a decision. A `book` is where to start from, and is left as it is after the last
    trade. `impact` is an extra cost that grows with the size of the trade."""
    signal, cost = p.table(forecast), pf.costs(p) if cost is None else cost
    close = bars.close[p.coins].to_numpy()
    price = (execution_price(bars) if price is None else price)[p.coins].to_numpy()
    funding = funding_paid(p, bars)
    first, last = (p.times.searchsorted(pd.Timestamp(t)) for t in (start, stop))
    book = book or Book()
    units, before = book.units.reindex(p.coins, fill_value=0.0), book.price.reindex(p.coins)
    units, before, rows = units.to_numpy(copy=True), before.to_numpy(copy=True), []
    for t in range(first, last):
        now = np.where(np.isfinite(close[t]), close[t], before)
        held = np.where(units == 0, 0.0, units * now)
        wanted = positions(held, signal[t - lag], p, t, cost[t])
        priced = np.isfinite(price[t])  # a coin whose prices stop is found out only now
        orders = np.where(priced & np.isfinite(close[t]), (wanted - held) / close[t], 0.0)
        paid = np.where(priced, np.abs(orders) * price[t], 0.0)
        units = np.where(priced, units + orders, 0.0)
        size = np.where(priced, units * np.nan_to_num(price[t]), 0.0)
        moved = price[t + 1] - price[t]
        ended = (units != 0) & ~np.isfinite(moved)
        extra = 0.0 if impact is None else paid**1.5 @ impact[t]
        rows.append((np.where(units == 0, 0.0, units * np.nan_to_num(moved)).sum(),
                     -(size * funding[t]).sum(),
                     paid @ cost[t] + extra + pf.DELISTED * np.abs(size[ended]).sum(), paid.sum(),
                     np.abs(size).sum(), size.sum(), int((np.abs(size) > 1e-4).sum())))  # fmt: skip
        before = price[t]
    held = units != 0
    book.units = pd.Series(units[held], p.coins[held], dtype=float)
    book.price = pd.Series(before[held], p.coins[held], dtype=float)
    names = ["price", "funding", "cost", "traded", "gross", "net_exposure", "coins"]
    out = pd.DataFrame(rows, p.times[first:last], names)
    return out.assign(net=out.price + out.funding - out.cost)
