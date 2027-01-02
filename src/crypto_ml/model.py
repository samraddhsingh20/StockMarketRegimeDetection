"""Gradient-boosted trees that forecast each coin's next 24 hours against the other coins."""

import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import Bars, Panel

HORIZON = 24  # hours
EMBARGO = 8  # extra hours between the end of the last training label and the first forecast
REFIT_MONTHS = 3
SEEDS = (1, 2)
TREES = 300
SETTINGS = {
    "objective": "regression", "learning_rate": 0.03, "num_leaves": 31, "min_data_in_leaf": 2000,
    "feature_fraction": 0.3, "bagging_fraction": 0.5, "bagging_freq": 1, "lambda_l2": 50,
    "verbose": -1,
}  # fmt: skip


def execution_price(bars: Bars) -> pd.DataFrame:
    """The average of the next hour's open, high, low and close: orders are spread over it."""
    return (bars.open + bars.high + bars.low + bars.close).shift(-1) / 4


def labels(p: Panel, bars: Bars, horizon: int = HORIZON, funding: bool = True) -> np.ndarray:
    """Return over the horizon in units of the coin's own volatility, minus the average coin's.

    With `funding`, it is the return of someone who holds the future: funding paid is taken off.
    """
    price = np.log(execution_price(bars)[p.coins])
    ahead = (price.shift(-horizon) - price).reindex(p.times).to_numpy(copy=True)
    if funding:
        step = (p.times[1] - p.times[0]) / pd.Timedelta(hours=1)
        steps = int(horizon / step)
        total = np.vstack([np.zeros(len(p.coins)), funding_paid(p, bars).cumsum(0)])
        ahead[:-steps] -= total[steps:-1] - total[: -steps - 1]
    y = np.where(p.tradable, ahead / (p.volatility * np.sqrt(horizon / 24)), np.nan)
    with np.errstate(invalid="ignore"):
        known = np.isfinite(y)
        average = np.where(known, y, 0).sum(1) / np.maximum(known.sum(1), 1)
    return np.clip(y - average[:, None], -5, 5)[p.time, p.coin]


def funding_paid(p: Panel, bars: Bars) -> np.ndarray:
    """Funding a long pays between one decision and the next. The day's total is spread evenly."""
    step = (p.times[1] - p.times[0]) / pd.Timedelta(hours=1)
    daily = bars.funding.reindex(index=p.times.normalize(), columns=p.coins)
    return np.nan_to_num(daily.to_numpy() * step / 24)


class Trees:
    def __init__(self, seeds: tuple[int, ...] = SEEDS, trees: int = TREES, **settings):
        self.seeds, self.trees, self.settings = seeds, trees, SETTINGS | settings
        self.boosters: list[lgb.Booster] = []

    def fit(self, x: pd.DataFrame, y: np.ndarray) -> "Trees":
        data = lgb.Dataset(x, y, free_raw_data=False)
        self.boosters = [
            lgb.train(self.settings | {"seed": s}, data, self.trees) for s in self.seeds
        ]
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return np.mean([b.predict(x) for b in self.boosters], axis=0)


class Ridge:
    """The linear baseline. It sees the same ranks and has no interactions."""

    def __init__(self, penalty: float = 3000.0):
        self.penalty = penalty

    def fit(self, x: pd.DataFrame, y: np.ndarray) -> "Ridge":
        self.names = [c for c in x if c.endswith("_rank")]
        a = np.nan_to_num(x[self.names].to_numpy("float64"))
        self.weight = np.linalg.solve(a.T @ a + self.penalty * np.eye(a.shape[1]), a.T @ y)
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return np.nan_to_num(x[self.names].to_numpy("float64")) @ self.weight


def training_rows(
    p: Panel, y: np.ndarray, date: pd.Timestamp, horizon: int = HORIZON
) -> np.ndarray:
    """Rows whose label had ended, with room to spare, before `date`."""
    return (p.times[p.time] < date - pd.Timedelta(hours=horizon + EMBARGO)) & np.isfinite(y)


def walk_forward(p: Panel, y: np.ndarray, first: str, last: str, make=Trees) -> np.ndarray:
    """Forecasts from models fitted only on earlier data, refitted every REFIT_MONTHS."""
    when, out = p.times[p.time], np.full(len(y), np.nan)
    for date in pd.date_range(first, last, freq=f"{REFIT_MONTHS}MS"):
        use = (when >= date) & (when < date + pd.DateOffset(months=REFIT_MONTHS))
        if use.any():
            old = training_rows(p, y, date)
            out[use] = make().fit(p.x[old], y[old]).predict(p.x[use])
    return out
