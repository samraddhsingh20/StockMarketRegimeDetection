"""Regime-aware portfolio allocation. RESEARCH_PLAN.md sets out the choices and the rules."""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd

from .data import TRADING_DAYS
from .walkforward import walk_forward

ASSETS = ("stocks", "bonds", "gold")
UNIVERSES = {"stocks": 1, "stocks+bonds": 2, "stocks+bonds+gold": 3}
COST = 5e-4
BORROW_SPREAD = 0.005 / TRADING_DAYS
TRADE_BAND = 0.10
MAX_EXPOSURE = 1.5
FIRST_TEST = "1998-01-01"
EWMA_DECAY = 0.97


@dataclass(frozen=True)
class Spec:
    """One version of the strategy. `observations="none"` is the control without an HMM."""

    universe: str = "stocks+bonds+gold"
    observations: str = "returns"  # returns, returns+vix, none
    n_states: int = 2
    weights: str = "inverse_vol"  # inverse_vol, risk_parity, min_variance
    vol_scale: bool = False
    trend: bool = False
    stress_cut: bool = False
    blend: bool = False  # average the regime covariance with the control's

    @property
    def n_assets(self) -> int:
        return UNIVERSES[self.universe]

    def label(self) -> str:
        return ", ".join(f"{k}={v}" for k, v in asdict(self).items())


def all_specs() -> tuple[list[Spec], list[Spec]]:
    """Every HMM version and every control, without duplicates."""
    schemes = {
        "stocks": ["inverse_vol"],
        "stocks+bonds": ["inverse_vol", "min_variance"],
        "stocks+bonds+gold": ["inverse_vol", "risk_parity", "min_variance"],
    }
    flags = (False, True)
    hmm, control = [], []
    for universe, options in schemes.items():
        for w, scale, trend in itertools.product(options, flags, flags):
            control.append(Spec(universe, "none", 0, w, scale, trend, False))
            for obs, k, cut, blend in itertools.product(
                ("returns", "returns+vix"), (2, 3), flags, flags
            ):
                hmm.append(Spec(universe, obs, k, w, scale, trend, cut, blend))
    return hmm, control


def neighbours(spec: Spec, pool: list[Spec]) -> list[Spec]:
    def distance(other: Spec) -> int:
        return sum(getattr(spec, f.name) != getattr(other, f.name) for f in fields(Spec))

    return [other for other in pool if distance(other) == 1]


def load_assets(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["date"], index_col="date")
    if not (frame.index.is_monotonic_increasing and frame.index.is_unique):
        raise ValueError("dates must be sorted and unique")
    if frame.isna().any().any():
        raise ValueError("data file contains missing values")
    return frame


@dataclass
class RiskForecast:
    """Made at each close for the next day."""

    cov: np.ndarray  # (T, N, N) daily covariance
    p_stress: np.ndarray  # (T,) probability of the most volatile regime
    index: pd.DatetimeIndex


def hmm_forecast(
    data: pd.DataFrame, n_assets: int, observations: str, n_states: int, first_test: str
) -> RiskForecast:
    features = np.log1p(data[list(ASSETS[:n_assets])])
    if observations == "returns+vix":
        features["vix_change"] = np.log(data["vix"]).diff()
    features = features.dropna()
    result = walk_forward(features, first_test, "YE", n_states=n_states, n_init=3)
    covs, stress = [], []
    for (_, probs), model in zip(
        result.probabilities.groupby(result.probabilities.index.year),
        result.models.values(),
        strict=True,
    ):
        params, sd = model.params_, model.std_[:n_assets]
        ahead = probs.to_numpy() @ params.trans  # P(S_{t+1} | x_1..x_t)
        within = params.covs[:, :n_assets, :n_assets] * np.outer(sd, sd)
        means = params.means[:, :n_assets] * sd
        # Law of total covariance: average within-regime covariance plus the spread of the means.
        centred = means[None] - (ahead @ means)[:, None]
        between = np.einsum("tk,tki,tkj->tij", ahead, centred, centred)
        covs.append(np.einsum("tk,kij->tij", ahead, within) + between)
        stress.append(ahead[:, -1])
    return RiskForecast(np.concatenate(covs), np.concatenate(stress), result.probabilities.index)


def ewma_forecast(data: pd.DataFrame, n_assets: int, decay: float, first_test: str) -> RiskForecast:
    x = data[list(ASSETS[:n_assets])]
    cov = x.ewm(alpha=1 - decay).cov()
    values = cov.to_numpy().reshape(len(x), n_assets, n_assets)
    keep = x.index >= first_test
    return RiskForecast(values[keep], np.zeros(keep.sum()), x.index[keep])


def make_forecast(
    data: pd.DataFrame, spec: Spec, first_test: str = FIRST_TEST
) -> RiskForecast:
    ewma = ewma_forecast(data, spec.n_assets, EWMA_DECAY, first_test)
    if spec.observations == "none":
        return ewma
    hmm = hmm_forecast(data, spec.n_assets, spec.observations, spec.n_states, first_test)
    return blend_forecasts(hmm, ewma) if spec.blend else hmm


def blend_forecasts(hmm: RiskForecast, ewma: RiskForecast) -> RiskForecast:
    if not hmm.index.equals(ewma.index):
        raise ValueError("forecasts must cover the same days")
    return RiskForecast((hmm.cov + ewma.cov) / 2, hmm.p_stress, hmm.index)


def base_weights(cov: np.ndarray, scheme: str) -> np.ndarray:
    """Long-only weights that sum to 1, for every day at once. Shape (T, N)."""
    n_days, n, _ = cov.shape
    if n == 1:
        return np.ones((n_days, 1))
    if scheme == "min_variance":
        # The long-only optimum is the unconstrained optimum on some subset of the assets.
        best, best_var = np.zeros((n_days, n)), np.full(n_days, np.inf)
        for size in range(1, n + 1):
            for subset in itertools.combinations(range(n), size):
                sub = cov[:, subset][:, :, subset]
                raw = np.linalg.solve(sub, np.ones((n_days, size, 1)))[..., 0]
                w = raw / raw.sum(axis=1, keepdims=True)
                var = np.einsum("ti,tij,tj->t", w, sub, w)
                better = (w >= 0).all(axis=1) & (var < best_var)
                full = np.zeros((n_days, n))
                full[:, subset] = w
                best[better], best_var[better] = full[better], var[better]
        return best
    w = 1 / np.sqrt(np.einsum("tii->ti", cov))
    if scheme == "risk_parity":
        # Cyclical coordinate descent on w'Cw/2 - sum(log w)/n (Griveau-Billion et al., 2013).
        w = w / np.sqrt(np.einsum("ti,tij,tj->t", w, cov, w))[:, None]
        for _ in range(100):
            for i in range(n):
                diag = cov[:, i, i]
                cross = np.einsum("tj,tj->t", cov[:, i], w) - diag * w[:, i]
                w[:, i] = (-cross + np.sqrt(cross**2 + 4 * diag / n)) / (2 * diag)
    elif scheme != "inverse_vol":
        raise ValueError(f"unknown weights: {scheme}")
    return w / w.sum(axis=1, keepdims=True)


def target_weights(data: pd.DataFrame, spec: Spec, forecast: RiskForecast) -> pd.DataFrame:
    names = list(ASSETS[: spec.n_assets])
    w = base_weights(forecast.cov, spec.weights)
    if spec.vol_scale:
        vol = pd.Series(np.sqrt(np.einsum("ti,tij,tj->t", w, forecast.cov, w)))
        scale = (vol.expanding().median() / vol).clip(upper=MAX_EXPOSURE)
        w = w * scale.to_numpy()[:, None]
    if spec.trend:
        excess = np.log1p(data[names]).sub(np.log1p(data["cash"]), axis=0)
        up = excess.rolling(TRADING_DAYS).sum().loc[forecast.index] > 0
        w = w * up.to_numpy()
    if spec.stress_cut:
        w = w.copy()
        w[:, 0] *= 1 - forecast.p_stress
    return pd.DataFrame(w, index=forecast.index, columns=names)


def simulate(
    targets: pd.DataFrame, data: pd.DataFrame, lag: int = 1, cost: float = COST
) -> pd.DataFrame:
    """Hold drifting weights, trading back to target only when the gap exceeds the band."""
    if lag < 1:
        raise ValueError("lag must be at least 1")
    names = list(targets.columns)
    asset = data.loc[targets.index, names].to_numpy()
    cash = data.loc[targets.index, "cash"].to_numpy()
    wanted = targets.to_numpy()
    held = np.zeros(len(names))
    net, turnover = np.empty(len(asset)), np.zeros(len(asset))
    weights = np.empty_like(asset)
    for t in range(len(asset)):
        if t >= lag:
            gap = np.abs(wanted[t - lag] - held).sum()
            if gap > TRADE_BAND:
                held, turnover[t] = wanted[t - lag].copy(), gap
        weights[t] = held
        idle = 1 - held.sum()
        gross = held @ asset[t] + idle * cash[t] + min(idle, 0.0) * BORROW_SPREAD
        net[t] = gross - turnover[t] * cost
        held = held * (1 + asset[t]) / (1 + gross)
    out = pd.DataFrame(weights, index=targets.index, columns=names)
    return out.assign(turnover=turnover, net=net, excess=net - cash)


def static_mix(data: pd.DataFrame, weights: list[float], index: pd.DatetimeIndex) -> pd.DataFrame:
    target = pd.DataFrame([weights] * len(index), index=index, columns=ASSETS[: len(weights)])
    return simulate(target, data)
