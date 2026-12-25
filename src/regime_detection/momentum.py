"""Scale the momentum factor by market regime. See MOMENTUM_PLAN.md.

The HMM learns regimes from the US only. Its inputs are already in units of each market's own
trailing volatility, so the same model can be applied to other regions.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .hmm import RegimeHMM
from .transfer import market_features

LAG = 2
COST = 0.002  # per unit of exposure: the factor has a long and a short leg, 10 bps each
BAND = 0.1
REFIT_YEARS = 5
INPUTS = {
    "own": [],
    "own+market trend": ["market_trend"],
    "own+market vol": ["market_vol"],
    "own+market trend+market vol": ["market_trend", "market_vol"],
    "own+own trend": ["own_trend"],
    "all": ["own_trend", "market_trend", "market_vol"],
}


@dataclass(frozen=True)
class Spec:
    inputs: str
    n_states: int


# The version fixed in MOMENTUM_PLAN.md before any test data was used.
CHOSEN = tuple(Spec(i, k) for i in ("own+market trend+market vol", "all") for k in (2, 3))
CHOSEN_CONTROL = "volatility scaling"  # the best rule without an HMM in development
CHOSEN_CAP = 1.5


def load_regions(data_dir: Path) -> dict[str, pd.DataFrame]:
    """Momentum factor return and market return above cash, by region."""
    raw = pd.read_csv(data_dir / "momentum_daily.csv", index_col="date", parse_dates=True)
    us = pd.read_csv(data_dir / "us_1926_daily.csv", index_col=0, parse_dates=True)
    us_market = us["market"] - us["cash"]
    regions = {"us": pd.DataFrame({"momentum": raw["us_momentum"], "market": us_market})}
    for r in ("europe", "japan", "asia_pacific"):
        regions[r] = pd.DataFrame({"momentum": raw[f"{r}_momentum"], "market": raw[f"{r}_market"]})
    return {r: d.dropna() for r, d in regions.items()}


def momentum_features(region: pd.DataFrame) -> pd.DataFrame:
    """Trailing inputs from the factor itself and from the market it trades in."""
    zero = pd.Series(0.0, region.index)
    own, market = (market_features(region[c], zero) for c in ("momentum", "market"))
    return pd.DataFrame(
        {
            "z_return": own["z_return"],
            "log_vol": own["log_vol"],
            "own_trend": own["trend"],
            "market_trend": market["trend"],
            "market_vol": market["log_vol"],
        }
    ).dropna()


def regime_forecasts(
    us: pd.DataFrame, target: pd.DataFrame, spec: Spec, first: int, last: int
) -> pd.DataFrame:
    """Forecast mean and variance of the factor, LAG days ahead, from filtered regimes.

    Every REFIT_YEARS the model is fitted on US data before that year, then applied to `target`.
    """
    cols = ["z_return", "log_vol", *INPUTS[spec.inputs]]
    x, years = target[cols].to_numpy(), target.index.year
    blocks = []
    for year in range(first, last + 1, REFIT_YEARS):
        train = us.loc[us.index.year < year, cols].to_numpy()
        model = RegimeHMM(spec.n_states, n_init=3).fit(train)
        p = model.filter(train)
        past, ahead = p[:-LAG], train[LAG:, 0]
        mean = past.T @ ahead / past.sum(axis=0)
        square = past.T @ ahead**2 / past.sum(axis=0)

        def moments(q: np.ndarray, m: np.ndarray = mean, s: np.ndarray = square):
            return q @ m, q @ s - (q @ m) ** 2

        train_mean, train_var = moments(p)
        seen = years < year + REFIT_YEARS
        use = (years >= year) & seen
        if not use.any():
            continue
        q = model.filter(x[seen])
        mu, var = moments(q)
        block = pd.DataFrame(
            {
                "mean": mu,
                "var": var,
                "p_most_volatile": q[:, -1],
                "p_worst_mean": q[:, mean.argmin()],
                "usual_vol": np.median(np.sqrt(train_var)),
                "usual_kelly": np.clip(train_mean / train_var, 0, None).mean(),
            },
            index=target.index[seen],
        )
        blocks.append(block[use[seen]])
    return pd.concat(blocks)


def kelly_exposure(forecast: pd.DataFrame, cap: float = CHOSEN_CAP) -> pd.Series:
    """Forecast mean over forecast variance, divided by its average in US training data."""
    return (forecast["mean"] / forecast["var"] / forecast["usual_kelly"]).clip(0, cap)


def average(exposures: Iterable[pd.Series]) -> pd.Series:
    return pd.concat(list(exposures), axis=1).mean(axis=1)


def volatility_ratio(features: pd.DataFrame) -> pd.Series:
    """Historical median volatility of the factor over its current volatility. No HMM."""
    vol = np.exp(features["log_vol"])
    return vol.expanding(252).median() / vol


def controls(features: pd.DataFrame, cap: float = CHOSEN_CAP) -> dict[str, pd.Series]:
    ratio, up = volatility_ratio(features), (features["market_trend"] > 0).astype(float)
    scale = ratio.clip(upper=cap)
    return {
        "volatility scaling": scale,
        "variance scaling": (ratio**2).clip(upper=cap),
        "market trend": up,
        "market trend + volatility scaling": up * scale,
    }


def simulate(target: pd.Series, factor: pd.Series) -> pd.DataFrame:
    """Net factor returns. Exposure set at close t earns from day t + LAG."""
    wanted, held, current = target.to_numpy(), np.zeros(len(target)), 0.0
    for t in range(LAG, len(wanted)):
        goal = wanted[t - LAG]
        if abs(goal - current) > BAND or (goal == 0 and current != 0):
            current = goal
        held[t] = current
    position = pd.Series(held, index=target.index)
    turnover = position.diff().abs().fillna(position.abs())
    excess = position * factor.loc[target.index] - turnover * COST
    return pd.DataFrame({"position": position, "turnover": turnover, "excess": excess})


# --- Round 5: smoother exposure, and momentum across whole markets -------------------------------

SMOOTH = 21  # days of exponential smoothing, chosen in scripts/momentum_refine.py
FORMATION, SKIP = 250, 20  # rank on the return from day -250 to day -21, like the French factors


def smooth(exposure: pd.Series, span: int = SMOOTH) -> pd.Series:
    return exposure.ewm(span=span).mean()


def cross_weights(returns: pd.DataFrame, eligible: pd.DataFrame | None = None) -> pd.DataFrame:
    """Weights set at each close: long the top third by past return, short the bottom third.

    `eligible` limits which columns may be ranked each day. Weights are equal within each side.
    """
    wealth = (1 + returns.fillna(0)).cumprod().where(returns.notna().cumsum() > 0)
    past = wealth.shift(SKIP) / wealth.shift(FORMATION) - 1
    if eligible is not None:
        past = past.where(eligible)
    rank, count = past.rank(axis=1, method="first"), past.notna().sum(axis=1)
    third = (count // 3).clip(lower=1)
    long = rank.gt(count - third, axis=0).div(third, axis=0)
    short = rank.le(third, axis=0).div(third, axis=0)
    return (long - short).where(count >= 9, axis=0)


def cross_momentum(returns: pd.DataFrame, eligible: pd.DataFrame | None = None) -> pd.DataFrame:
    """Momentum factor and market returns.

    Weights use returns up to day t and earn from day t + 1. Like the French factors, no cost of
    trading inside the factor is charged.
    """
    weights = cross_weights(returns, eligible)
    factor = (weights.shift(1) * returns.fillna(0)).sum(axis=1, min_count=1)
    market = returns if eligible is None else returns.where(eligible.shift(1, fill_value=False))
    return pd.DataFrame({"momentum": factor, "market": market.mean(axis=1)}).dropna()


def risk_weight(region: pd.DataFrame, target_vol: float = 0.1) -> pd.Series:
    """Constant-risk scaling so that currencies and stock indices count equally when pooled."""
    long_run = market_features(region["momentum"], pd.Series(0.0, region.index))["long_run"]
    return (target_vol / (long_run * np.sqrt(252))).shift(LAG)
