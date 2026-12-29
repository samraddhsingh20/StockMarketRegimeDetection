"""Hidden regimes as a trading signal across futures markets, with every trade charged.

Each market is assumed to be in a hidden up or down regime. The forward filter turns past returns
into a probability of each, and the position follows the expected return that implies.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

YEAR = 252
LAG = 2  # a position decided at close t is traded at close t + 1 and earns from day t + 2
COST_FLOOR = 0.03  # no trade is assumed cheaper than 3% of the market's usual daily move


def daily_vol(adjusted: pd.DataFrame) -> pd.DataFrame:
    """Usual daily move in price points, known at each close."""
    change = adjusted.diff()
    recent = change.ewm(span=64, min_periods=60).std()
    slow = change.ewm(span=1260, min_periods=60).std()
    return (0.7 * recent + 0.3 * slow).clip(lower=0.3 * slow)


def scaled_returns(adjusted: pd.DataFrame, vol: pd.DataFrame) -> pd.DataFrame:
    """Daily moves in units of the volatility expected the day before."""
    return adjusted.diff() / vol.shift(1)


# --- The regime model ----------------------------------------------------------------------------


@dataclass(frozen=True)
class TrendHMM:
    """Gaussian HMM with one set of parameters shared by every market."""

    start: np.ndarray
    transition: np.ndarray
    mean: np.ndarray
    var: np.ndarray

    def _density(self, x: np.ndarray) -> np.ndarray:
        """Likelihood of each (day, market) in each state. Missing days say nothing."""
        gap = x[..., None] - self.mean
        b = np.exp(-0.5 * gap**2 / self.var) / np.sqrt(2 * np.pi * self.var)
        return np.where(np.isnan(b), 1.0, np.maximum(b, 1e-300))

    def filter(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """P(state on day t | days up to t) for all markets at once, and the scaling factors."""
        b = self._density(x)
        alpha, scale = np.empty_like(b), np.empty(b.shape[:2])
        belief = np.broadcast_to(self.start, b.shape[1:])
        for t in range(len(x)):
            joint = (belief if t == 0 else belief @ self.transition) * b[t]
            scale[t] = joint.sum(axis=1)
            belief = alpha[t] = joint / scale[t][:, None]
        return alpha, scale

    def expected_mean(self, x: np.ndarray) -> np.ndarray:
        """Expected scaled return LAG days ahead."""
        alpha, _ = self.filter(x)
        return alpha @ np.linalg.matrix_power(self.transition, LAG) @ self.mean


def baum_welch(x: np.ndarray, model: TrendHMM, n_iter: int, free_var: bool) -> TrendHMM:
    """Pooled Baum-Welch: expected counts are added up over markets before each update."""
    seen = ~np.isnan(x)
    filled = np.where(seen, x, 0.0)
    for _ in range(n_iter):
        b = model._density(x)
        alpha, scale = model.filter(x)
        beta = np.ones(alpha.shape[1:])
        gamma = np.empty_like(alpha)
        moves = np.zeros_like(model.transition)
        gamma[-1] = alpha[-1]
        for t in range(len(x) - 2, -1, -1):
            weighted = b[t + 1] * beta / scale[t + 1][:, None]
            live = seen[t + 1]
            moves += model.transition * (alpha[t][live].T @ weighted[live])
            beta = weighted @ model.transition.T
            gamma[t] = alpha[t] * beta
        weight = gamma * seen[..., None]
        total = weight.sum(axis=(0, 1))
        mean = (weight * filled[..., None]).sum(axis=(0, 1)) / total
        square = (weight * (filled[..., None] - mean) ** 2).sum(axis=(0, 1))
        var = square / total if free_var else np.full(len(mean), square.sum() / total.sum())
        transition = moves / moves.sum(axis=1, keepdims=True)
        model = TrendHMM(total / total.sum(), transition, mean, var)
    return model


# --- Signals -------------------------------------------------------------------------------------

CLIP = 1.5  # one wild day should not look like a new regime
SMOOTH = 5  # days of exponential smoothing, which cuts trading
REFIT_YEARS = 5
FIT_FROM = "1975"
# Average absolute size of each signal in 1980-1999, so that both count equally from then on.
UNITS = {"regime": 0.368, "carry": 0.470, "both": 0.749}
CAP = 2.0


def up_down_model(n_states: int = 2) -> TrendHMM:
    """Starting point for Baum-Welch: 100-day regimes with small mirrored drifts."""
    stay = 0.99 if n_states == 2 else 0.985
    move = (1 - stay) / (n_states - 1)
    transition = np.full((n_states, n_states), move) + np.eye(n_states) * (stay - move)
    mean = np.linspace(-0.07, 0.07, n_states)
    return TrendHMM(np.full(n_states, 1 / n_states), transition, mean, np.ones(n_states))


def fit_regimes(z: pd.DataFrame, n_states: int = 2, clip: float = CLIP) -> TrendHMM:
    """Fit on every market and its mirror image, so that up and down are treated alike."""
    x = z.clip(-clip, clip).to_numpy()
    return baum_welch(np.hstack([x, -x]), up_down_model(n_states), n_iter=40, free_var=False)


def regime_signal(z: pd.DataFrame, first: int, last: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Expected drift two days ahead as a share of the regime's drift, between -1 and 1.

    Refitted every REFIT_YEARS years on earlier data only. Also returns each fit's parameters.
    """
    blocks, fits = [], {}
    for year in range(first, last + 1, REFIT_YEARS):
        model = fit_regimes(z.loc[FIT_FROM : str(year - 1)])
        until = str(min(year + REFIT_YEARS - 1, last))
        seen = z.loc[:until]
        drift = model.expected_mean(seen.clip(-CLIP, CLIP).to_numpy()) / model.mean.max()
        smooth = pd.DataFrame(drift, seen.index, seen.columns).ewm(span=SMOOTH).mean()
        blocks.append(smooth.loc[str(year) :])
        fits[year] = {"drift_per_day": model.mean.max(), "variance": model.var[0],
                      "days_per_regime": 1 / (1 - model.transition[0, 0])}  # fmt: skip
    return pd.concat(blocks), pd.DataFrame(fits).T


def carry_signal(data: dict[str, pd.DataFrame], vol: pd.DataFrame) -> pd.DataFrame:
    """Return if prices along the futures curve stay put, per year and per unit of yearly risk."""
    yearly = data["carry"] / (vol * np.sqrt(YEAR))
    return yearly.rolling(90, min_periods=40).mean().clip(-1.5, 1.5)


def unit(signal: pd.DataFrame, size: float, live: pd.DataFrame) -> pd.DataFrame:
    return (signal / size).clip(-CAP, CAP).where(live.reindex(signal.index))


def combine(first: pd.DataFrame, carry: pd.DataFrame) -> pd.DataFrame:
    """Equal weights. Carry counts as zero where the next contract's price is missing."""
    return ((first + carry.reindex(first.index).fillna(0.0)) / 2 / UNITS["both"]).clip(-CAP, CAP)


def simple_trend(adjusted: pd.DataFrame, live: pd.DataFrame, days: int = 250) -> pd.DataFrame:
    """The benchmark: long if the price is above its level a year ago, short if below."""
    return np.sign(adjusted - adjusted.shift(days)).where(live)


# --- Portfolio and costs -------------------------------------------------------------------------


def risk_shares(live: pd.DataFrame, groups: dict[str, str]) -> pd.DataFrame:
    """Equal risk to each asset class with a live market, then to each market in it."""
    group = pd.Series(groups)[live.columns]
    per_class = live.T.groupby(group).sum().T
    classes = (per_class > 0).sum(axis=1)
    size = per_class.loc[:, group.to_numpy()].to_numpy()
    return live / np.where(size == 0, np.nan, size) / classes.to_numpy()[:, None]


def backtest(
    forecast: pd.DataFrame,
    data: dict[str, pd.DataFrame],
    groups: dict[str, str],
    cost_multiple: float = 1.0,
    buffer: float = 0.3,
) -> pd.DataFrame:
    """Daily portfolio return in units of risk, before and after costs, and turnover.

    A market is traded only when its position is further from target than `buffer` times its
    average size. Every trade and both trades of every contract switch are charged.
    """
    vol = daily_vol(data["adjusted"])
    adjusted = data["adjusted"]
    forecast = forecast.reindex(adjusted.index)
    shares = risk_shares((forecast.notna() & vol.notna()).astype(float), groups)
    target = (forecast * shares).fillna(0.0).to_numpy()
    band = buffer * shares.fillna(0.0).to_numpy()
    held, position = np.zeros_like(target), np.zeros(target.shape[1])
    for t in range(LAG, len(target)):
        want, edge = target[t - LAG], band[t - LAG]
        position = np.clip(position, want - edge, want + edge)
        held[t] = position
    usual = vol.shift(1)
    returns = (adjusted.diff() / usual).fillna(0.0).to_numpy()
    # Contracts are position / volatility, so a change in volatility is also a trade.
    contracts = held / usual.to_numpy()
    contracts = np.where(np.isfinite(contracts), contracts, 0.0)
    before = np.vstack([np.zeros(held.shape[1]), contracts[:-1]])
    lots = np.abs(contracts - before) + 2 * np.abs(before) * data["rolled"].to_numpy()
    per_lot = data["price"].abs().mul(data["cost"]["cost"], axis=1).shift(1)
    per_lot = np.fmax(per_lot.to_numpy(), COST_FLOOR * usual.fillna(0.0).to_numpy())
    cost = (lots * np.nan_to_num(per_lot)).sum(axis=1) * cost_multiple
    gross = (held * returns).sum(axis=1)
    return pd.DataFrame(
        {
            "gross": gross,
            "net": gross - cost,
            "traded": (np.abs(contracts - before) * usual.fillna(0.0).to_numpy()).sum(axis=1),
        },
        index=adjusted.index,
    )
