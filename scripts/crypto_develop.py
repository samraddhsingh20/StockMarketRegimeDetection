"""Development for round 10 of MOMENTUM_PLAN.md. Reads 2017-2023 only.

Usage: python scripts/crypto_develop.py path/to/crypto_dev.parquet
"""

import sys

import numpy as np
import pandas as pd

from regime_detection.crypto.simulate import simulate
from regime_detection.crypto.strategy import (
    DAYS,
    TARGET_VOL,
    WEIGHTS,
    Market,
    Models,
    combine,
    fit_models,
    sleeves,
    stress_probability,
    tilt,
    universe,
)

START, END = "2018-07-01", "2023-12-31"
OURS, FIXED = "Regime-weighted", "Fixed weights"
NO_HMM = "Fixed weights, no HMM at all"
COINS, BITCOIN = "Hold every coin", "Hold bitcoin"
CASES = {"2x cost": {"cost_multiple": 2}, "3x cost": {"cost_multiple": 3},
         "two days later": {"lag": 3}, "traded at once": {"lag": 0}}  # fmt: skip


def load(path: str, last: str) -> Market:
    long = pd.read_parquet(path)
    long = long[long["date"] <= last]
    wide = {c: long.pivot(index="date", columns="coin", values=c)
            for c in ("close", "volume", "funding")}  # fmt: skip
    close = wide["close"]
    ended = close.bfill().isna()
    return Market(close.ffill(limit=5).mask(ended), wide["volume"], wide["funding"])


def portfolios(market: Market, models: Models) -> dict[str, pd.DataFrame]:
    parts, returns = sleeves(market, models), market.returns
    leaning = tilt(parts, stress_probability(market, models))
    out = {
        OURS: combine(leaning, returns, WEIGHTS),
        FIXED: combine(parts, returns, WEIGHTS),
        NO_HMM: combine(parts, returns, WEIGHTS | {"regime": 0.0}),
    }
    for name in WEIGHTS:
        out[f"Only {name}"] = combine(parts, returns, {name: 1.0})
    held = universe(market).astype(float)
    level = held.div(held.sum(axis=1).clip(lower=5), axis=0)
    risk = (level.shift(1) * returns).sum(axis=1).ewm(span=45, min_periods=20).std()
    scale = (TARGET_VOL / (risk * np.sqrt(DAYS))).clip(upper=2)
    out[COINS] = level.mul(scale, axis=0).fillna(0.0)
    out[BITCOIN] = pd.DataFrame(0.0, returns.index, returns.columns).assign(BTCUSDT=1.0)
    return out


def sharpe(x: pd.Series) -> float:
    return float(x.mean() / x.std() * np.sqrt(DAYS))


def describe(run: pd.DataFrame) -> dict[str, float]:
    x = run["profit"]
    wealth = (1 + x).cumprod()
    row = {"sharpe": sharpe(x), "return_pct": (wealth.iloc[-1] ** (DAYS / len(x)) - 1) * 100,
           "volatility_pct": x.std() * np.sqrt(DAYS) * 100,
           "worst_fall_pct": (wealth / wealth.cummax().clip(lower=1) - 1).min() * 100,
           "traded_per_year": run.traded.mean() * DAYS, "gross": run.gross.mean(),
           "price_pct": run.price.sum() * 100, "funding_pct": run.funding.sum() * 100,
           "cost_pct": run.cost.sum() * 100}  # fmt: skip
    return row | {str(y): sharpe(v) for y, v in x.groupby(x.index.year)}


if __name__ == "__main__":
    market = load(sys.argv[1], END)
    models = fit_models(market, 2023)
    rules = portfolios(market, models)
    rows = {n: describe(simulate(w, market).loc[START:]) for n, w in rules.items()}
    for label, k in CASES.items():
        rows[f"{OURS}, {label}"] = describe(simulate(rules[OURS], market, **k).loc[START:])
    print(pd.DataFrame(rows).T.round(2).to_string())
