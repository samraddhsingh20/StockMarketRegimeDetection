"""Learn regimes on the US market and apply them to other markets. See INTERNATIONAL_PLAN.md."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, fields

import numpy as np
import pandas as pd

from .backtest import sharpe
from .data import TRADING_DAYS
from .hmm import RegimeHMM

LAG = 2
COST = 1e-3
BAND = 0.2
MAX_EXPOSURE = 1.5
BORROW_SPREAD = 0.005 / TRADING_DAYS
REFIT_YEARS = 5
LONG_RUN = 1260
MIN_HISTORY = 252


@dataclass(frozen=True)
class Version:
    trend_input: bool = False
    n_states: int = 2
    signal: str = "calm"  # none, calm, positive, kelly
    vol_scale: bool = False


CONTROLS = ("vol_scale", "low_vol", "low_vol+scale", "trend", "trend+scale")


def all_versions() -> list[Version]:
    return [
        Version(trend, k, signal, scale)
        for trend, k, signal, scale in itertools.product(
            (False, True), (2, 3), ("none", "calm", "positive", "kelly"), (False, True)
        )
        if signal != "none" or scale
    ]


def neighbours(version: Version, pool: list[Version]) -> list[Version]:
    return [
        v
        for v in pool
        if sum(getattr(v, f.name) != getattr(version, f.name) for f in fields(Version)) == 1
    ]


def market_features(asset: pd.Series, cash: pd.Series) -> pd.DataFrame:
    """Inputs in units of the market's own trailing volatility, so markets are comparable."""
    asset = asset.dropna()
    excess = np.log1p(asset) - np.log1p(cash.loc[asset.index])
    long_run = excess.rolling(LONG_RUN, min_periods=MIN_HISTORY).std()
    short = excess.ewm(span=21, min_periods=21).std()
    trend = excess.rolling(200).sum() / (long_run * np.sqrt(200))
    return pd.DataFrame(
        {
            "z_return": excess / long_run,
            "log_vol": np.log(short / long_run),
            "trend": trend,
            "long_run": long_run,
        }
    ).dropna()


@dataclass
class RegimeModel:
    """An HMM plus what each regime meant for returns, both from US training data only."""

    hmm: RegimeHMM
    forward_mean: np.ndarray  # mean standardised excess return LAG days later, per regime
    kelly_scale: float
    median_vol: float

    def forecasts(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Filtered probabilities, forecast mean and forecast volatility, standardised."""
        probs = self.hmm.filter(x)
        params = self.hmm.params_
        ahead = probs @ params.trans
        mean = params.means[:, 0] * self.hmm.std_[0] + self.hmm.mean_[0]
        var = params.covs[:, 0, 0] * self.hmm.std_[0] ** 2
        vol = np.sqrt(ahead @ (var + mean**2) - (ahead @ mean) ** 2)
        return probs, probs @ self.forward_mean, vol


def columns(trend_input: bool) -> list[str]:
    return ["z_return", "log_vol"] + (["trend"] if trend_input else [])


def fit_regime_model(us: pd.DataFrame, trend_input: bool, n_states: int) -> RegimeModel:
    x = us[columns(trend_input)].to_numpy()
    model = RegimeModel(RegimeHMM(n_states, n_init=3).fit(x), np.zeros(n_states), 1.0, 1.0)
    probs = model.hmm.filter(x)[:-LAG]
    model.forward_mean = probs.T @ x[LAG:, 0] / probs.sum(axis=0)
    _, mean, vol = model.forecasts(x)
    raw = np.clip(mean / vol**2, 0, None)
    model.kelly_scale = 1 / raw.mean() if raw.mean() > 0 else 0.0
    model.median_vol = float(np.median(vol))
    return model


def fit_schedule(
    us_features: pd.DataFrame, trend_input: bool, n_states: int, first: int, last: int
) -> dict[int, RegimeModel]:
    """Models keyed by the first year they are used; each sees only earlier years."""
    return {
        year: fit_regime_model(us_features[: str(year - 1)], trend_input, n_states)
        for year in range(first, last + 1, REFIT_YEARS)
    }


def exposures(
    features: pd.DataFrame, models: dict[int, RegimeModel], versions: list[Version]
) -> pd.DataFrame:
    """Target exposure at each close for versions that share one HMM specification."""
    x = features[columns(versions[0].trend_input)].to_numpy()
    years = features.index.year.to_numpy()
    out = {v: np.full(len(x), np.nan) for v in versions}
    for first, model in models.items():
        use = (years >= first) & (years < first + REFIT_YEARS)
        if not use.any():
            continue
        end = np.flatnonzero(use)[-1] + 1
        probs, mean, vol = (f[use[:end]] for f in model.forecasts(x[:end]))
        base = {
            "none": np.ones(len(probs)),
            "calm": 1 - probs[:, -1],
            "positive": (mean > 0).astype(float),
            "kelly": np.clip(mean / vol**2 * model.kelly_scale, 0, None),
        }
        for v in versions:
            w = base[v.signal] * (model.median_vol / vol if v.vol_scale else 1.0)
            out[v][use] = np.clip(w, 0, MAX_EXPOSURE)
    return pd.DataFrame(out, index=features.index).dropna()


def control_exposures(features: pd.DataFrame) -> pd.DataFrame:
    vol = np.exp(features["log_vol"])
    median = vol.expanding(MIN_HISTORY).median()
    scale = (median / vol).clip(upper=MAX_EXPOSURE)
    low, up = (vol < median).astype(float), (features["trend"] > 0).astype(float)
    out = pd.DataFrame(
        {
            "vol_scale": scale,
            "low_vol": low,
            "low_vol+scale": low * scale,
            "trend": up,
            "trend+scale": up * scale,
        }
    )
    return out[median.notna()]


def simulate(target: pd.Series, asset: pd.Series, cash: pd.Series) -> pd.DataFrame:
    """Net returns with a no-trade band. The target from close t earns from day t + LAG on."""
    wanted = target.to_numpy()
    held = np.zeros(len(wanted))
    current = 0.0
    for t in range(LAG, len(wanted)):
        goal = wanted[t - LAG]
        if abs(goal - current) > BAND or (goal == 0 and current != 0):
            current = goal
        held[t] = current
    position = pd.Series(held, index=target.index)
    turnover = position.diff().abs().fillna(position.abs())
    excess = (
        position * (asset.loc[target.index] - cash.loc[target.index])
        - (position - 1).clip(lower=0) * BORROW_SPREAD
        - turnover * COST
    )
    return pd.DataFrame({"position": position, "turnover": turnover, "excess": excess})


def pool(books: dict[str, pd.Series]) -> pd.Series:
    """Equal weight across the markets available each day."""
    return pd.DataFrame(books).mean(axis=1)


def sharpe_gain(strategy: pd.Series, hold: pd.Series) -> float:
    return sharpe(strategy) - sharpe(hold)
