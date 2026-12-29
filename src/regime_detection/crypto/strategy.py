"""Four signals on liquid crypto perpetual futures, combined into one portfolio.

1. Relative strength: long coins high in their recent price range, short coins low in it, measured
   against the average coin, so it makes no bet on the whole market.
2. Market regime: one hidden Markov model, shared by all coins, finds up and down spells. The
   average coin's state sets a long or short position in the whole market.
3. Carry: long coins whose buyers are paid funding, short coins whose buyers pay a lot.
4. Low volatility: long calm coins, short wild ones.

A second hidden Markov model finds calm and stressed markets. In a calm market the first two signals
get more weight, and in a stressed one the last two do.

The backtest and the paper-trading system both call `target_weights`, so they cannot drift apart.
Frames are days by coins. A row holds what was known at that day's close, 00:00 UTC.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

from regime_detection.futures import TrendHMM, fit_regimes

DAYS = 365
UNIVERSE, MIN_VOLUME, MIN_AGE, VOLUME_DAYS = 30, 2e6, 60, 30
RANGES = (15, 20, 25, 30, 40)  # days in the price ranges
VOL_SPAN, VOL_FLOOR = 30, 0.01
CLIP = 3.0  # daily moves are cut at three units of volatility before the HMM sees them
WEIGHTS = {"relative": 1.0, "regime": 0.5, "carry": 0.5, "low_vol": 0.5}
CALM_SLEEVES = ("relative", "regime")
TILT = 0.5  # a sleeve gets 1.5 times its weight in its own regime and 0.5 times in the other
TARGET_VOL = 0.15  # yearly
MAX_COIN, MAX_GROSS = 0.25, 2.0  # share of equity in one coin, and in all of them
FIRST_FIT_YEAR = 2018


@dataclass(frozen=True)
class Market:
    """Daily prices, dollar volume and funding (the rate longs paid shorts that day)."""

    close: pd.DataFrame
    volume: pd.DataFrame
    funding: pd.DataFrame

    @property
    def returns(self) -> pd.DataFrame:
        return self.close.pct_change(fill_method=None)

    def until(self, date) -> "Market":
        return Market(self.close.loc[:date], self.volume.loc[:date], self.funding.loc[:date])


def volatility(returns: pd.DataFrame) -> pd.DataFrame:
    span = returns.clip(-0.5, 0.5).ewm(span=VOL_SPAN, min_periods=20)
    return span.std().clip(lower=VOL_FLOOR)


def universe(market: Market, size: int = UNIVERSE, skip: int = 0) -> pd.DataFrame:
    """The most traded coins of the past month that have traded for at least 60 days.

    `skip` leaves out the largest coins, to try the rule on the ones after them.
    """
    typical = market.volume.rolling(VOLUME_DAYS, min_periods=20).median()
    traded = market.returns.notna()
    rank = typical.rank(axis=1, ascending=False)
    top = (rank > skip) & (rank <= skip + size)
    return top & (typical > MIN_VOLUME) & (traded.cumsum() >= MIN_AGE) & traded


def range_position(close: pd.DataFrame, days: int) -> pd.DataFrame:
    """+1 at the highest close of the last `days`, -1 at the lowest."""
    low, high = close.rolling(days).min(), close.rolling(days).max()
    return ((close - low) / (high - low).replace(0, np.nan)) * 2 - 1


def scaled_moves(market: Market) -> pd.DataFrame:
    returns = market.returns
    moves = np.log(market.close).diff() / volatility(returns).shift(1)
    return moves.where(returns.notna().cumsum() > 30).clip(-CLIP, CLIP)


@dataclass(frozen=True)
class StressModel:
    """Two-state Gaussian HMM of the market's daily move and how widely coins differ that day."""

    start: np.ndarray
    transition: np.ndarray
    mean: np.ndarray  # states by features
    var: np.ndarray
    scale: np.ndarray

    def filter(self, x: np.ndarray) -> np.ndarray:
        """P(stressed | days up to and including this one). State 1 is the stressed one."""
        belief, out = self.start, np.empty(len(x))
        for t, row in enumerate(x / self.scale):
            if np.isfinite(row).all():
                log = -0.5 * ((row - self.mean) ** 2 / self.var + np.log(self.var)).sum(axis=1)
                belief = belief * np.exp(log - log.max()) + 1e-300
                belief = belief / belief.sum()
            out[t] = belief[1]
            belief = belief @ self.transition
        return out


def market_features(market: Market) -> pd.DataFrame:
    """The average coin's return, and the log of the spread between coins."""
    returns = market.returns.where(universe(market).shift(1, fill_value=False))
    spread = np.log(returns.std(axis=1).clip(lower=0.005))
    return pd.DataFrame({"move": returns.mean(axis=1), "spread": spread})


def fit_stress(x: np.ndarray) -> StressModel:
    """EM from one fixed starting point, so there is no random seed."""
    x = x[np.isfinite(x).all(axis=1)]
    scale = x.std(axis=0)
    model = GaussianHMM(
        2, covariance_type="diag", n_iter=100, tol=1e-4, min_covar=1e-3, init_params=""
    )
    model.startprob_ = np.array([0.5, 0.5])
    model.transmat_ = np.array([[0.95, 0.05], [0.05, 0.95]])
    centre = x.mean(axis=0) / scale
    model.means_ = np.array([centre + [0, -0.7], centre + [0, 0.7]])
    model.covars_ = np.array([[0.25, 0.25], [3.24, 3.24]])
    model.fit(x / scale)
    order = np.argsort(model.means_[:, 1])
    var = np.array([np.diag(c) for c in model.covars_])
    return StressModel(
        np.maximum(model.startprob_[order], 1e-12), model.transmat_[np.ix_(order, order)],
        model.means_[order], var[order], scale,
    )  # fmt: skip


@dataclass(frozen=True)
class Models:
    """Fitted models, keyed by the first day each may be used."""

    trend: dict[pd.Timestamp, TrendHMM] = field(default_factory=dict)
    stress: dict[pd.Timestamp, StressModel] = field(default_factory=dict)

    def save(self, path: Path) -> None:
        def plain(models: dict) -> dict:
            return {str(k.date()): {f: np.asarray(v).tolist() for f, v in vars(m).items()}
                    for k, m in models.items()}  # fmt: skip

        path.write_text(json.dumps({"trend": plain(self.trend), "stress": plain(self.stress)}))

    @classmethod
    def load(cls, path: Path) -> "Models":
        raw = json.loads(path.read_text())

        def build(kind: type, models: dict) -> dict:
            return {pd.Timestamp(k): kind(**{f: np.array(v) for f, v in m.items()})
                    for k, m in models.items()}  # fmt: skip

        return cls(build(TrendHMM, raw["trend"]), build(StressModel, raw["stress"]))


def fit_models(market: Market, last_year: int) -> Models:
    """One pair of models a year, fitted on earlier days only."""
    moves, held, features = scaled_moves(market), universe(market), market_features(market)
    trend, stress = {}, {}
    for year in range(FIRST_FIT_YEAR, last_year + 1):
        start = pd.Timestamp(year=year, month=6 if year == FIRST_FIT_YEAR else 1, day=1)
        past = moves[moves.index < start]
        if year > FIRST_FIT_YEAR:
            past = past.where(held)
        past = past.loc[:, past.notna().sum() > 40]
        trend[start] = fit_regimes(past, 2, CLIP)
        stress[start] = fit_stress(features[features.index < start].to_numpy())
    return Models(trend, stress)


def by_period(models: dict, index: pd.DatetimeIndex):
    """Each model with the days it is in charge of."""
    starts = sorted(models)
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else pd.Timestamp.max
        use = (index >= start) & (index < end)
        if use.any():
            yield models[start], use


def stress_probability(market: Market, models: Models) -> pd.Series:
    x = market_features(market)
    out = pd.Series(np.nan, x.index)
    for model, use in by_period(models.stress, x.index):
        out[use] = model.filter(x.to_numpy())[use]
    return out


def regime_signal(market: Market, models: Models) -> pd.DataFrame:
    """Each coin's expected move next day, from -1 (surely in a down spell) to +1 (up spell)."""
    moves = scaled_moves(market)
    out = pd.DataFrame(np.nan, moves.index, moves.columns)
    for model, use in by_period(models.trend, moves.index):
        out[use] = (model.expected_mean(moves.to_numpy()) / model.mean.max())[use]
    return out


def ranked(signal: pd.DataFrame, held: pd.DataFrame) -> pd.DataFrame:
    rank = signal.where(held).rank(axis=1, pct=True)
    return rank.sub(rank.mean(axis=1), axis=0) * 2


def sleeve(signal: pd.DataFrame, returns: pd.DataFrame, held: pd.DataFrame) -> pd.DataFrame:
    """Risk-weight a signal across coins, then scale it to a steady 1% a day of volatility."""
    size = (signal / volatility(returns)).where(held, 0.0).fillna(0.0)
    size = size.div(held.sum(axis=1).clip(lower=5), axis=0) * 0.01
    past = (size.shift(1) * returns).sum(axis=1)
    risk = past.ewm(span=45, min_periods=20).std().clip(lower=0.001)
    return size.mul((0.01 / risk).clip(upper=6), axis=0).fillna(0.0)


def sleeves(
    market: Market, models: Models | None, held: pd.DataFrame | None = None
) -> dict[str, pd.DataFrame]:
    """The four signals as positions. Without models the market-regime signal is left out."""
    returns, held = market.returns, universe(market) if held is None else held
    strength = sum(range_position(market.close, n) for n in RANGES) / len(RANGES)
    strength = strength.where(held)
    funding = market.funding.fillna(0.0).rolling(7).mean()
    signals = {
        "relative": strength.sub(strength.mean(axis=1), axis=0),
        "carry": ranked(-funding, held),
        "low_vol": ranked(-volatility(returns), held),
    }
    if models is not None:
        state = regime_signal(market, models).where(held).mean(axis=1)
        signals["regime"] = held.astype(float).mul(state, axis=0)
    return {name: sleeve(s, returns, held) for name, s in signals.items()}


def combine(
    parts: dict[str, pd.DataFrame], returns: pd.DataFrame, weights: dict[str, float]
) -> pd.DataFrame:
    """Add the sleeves, aim at 15% yearly volatility, then apply the position limits."""
    total = sum(parts[name] * w for name, w in weights.items() if w and name in parts)
    past = (total.shift(1) * returns).sum(axis=1)
    risk = past.ewm(span=45, min_periods=20).std().clip(lower=0.001) * np.sqrt(DAYS)
    total = total.mul(TARGET_VOL / risk, axis=0).clip(-MAX_COIN, MAX_COIN)
    gross = total.abs().sum(axis=1)
    return total.mul((MAX_GROSS / gross).clip(upper=1), axis=0).fillna(0.0)


def tilt(parts: dict[str, pd.DataFrame], stressed: pd.Series) -> dict[str, pd.DataFrame]:
    """Shift weight to the first two sleeves in calm markets and to the last two in stress."""
    lean = TILT * (2 * stressed.fillna(0.5) - 1)
    return {name: part.mul(1 - lean if name in CALM_SLEEVES else 1 + lean, axis=0)
            for name, part in parts.items()}  # fmt: skip


def target_weights(market: Market, models: Models) -> pd.DataFrame:
    """Wanted position in each coin as a share of equity, for every day."""
    parts = tilt(sleeves(market, models), stress_probability(market, models))
    return combine(parts, market.returns, WEIGHTS)


def simple_weights(
    market: Market, size: int = UNIVERSE, skip: int = 0, weights: dict[str, float] | None = None
) -> pd.DataFrame:
    """The same portfolio with no hidden Markov model: relative strength, carry, low volatility."""
    parts = sleeves(market, None, universe(market, size, skip))
    return combine(parts, market.returns, weights or WEIGHTS)
