"""Hedged funding income on crypto perpetual futures, switched on and off by an HMM.

A perpetual future never expires. Several times a day the longs pay the shorts a "funding" fee (or
the shorts pay the longs), which keeps its price near the coin's own price. Holding the coin and
shorting the same amount of its perpetual earns that fee with almost no price risk. The fee is large
in some spells and below the return on cash in others, so the question is when to hold the position.

All frames are days by coins. A row holds what was known at that day's close, 00:00 UTC.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

DAYS = 365  # these markets trade every day
UNIVERSE = 30  # coins that may be held
VOLUME_DAYS = 30  # days in the median volume that ranks them
MIN_AGE = 45  # days of prices needed first
CAPITAL = 4 / 3  # money tied up per 1 of hedged position: the coin in full, plus a third as margin
CAP, GROSS = 0.10, 0.75  # most in one coin, and in total (0.75 x 4/3 = all of the capital)
COST = 0.0020  # per trade of the pair, both legs together: fees 15 bps, spreads and slippage 5
BUFFER = 0.25  # a position is resized only when it is this far from its target
LAG = 1  # decided at one close, traded at the next
STUCK_DAYS, STUCK_LOSS = 4, 0.01  # no price for this long: closed at a 1% loss
CLIP = (-30.0, 60.0)  # daily funding in basis points, limits for one coin in the market average
REFIT_MONTHS = 3
HORIZON = 20  # days ahead over which income must repay the two trades
COIN_DAYS = 14
FIRST_OBSERVATION = "2020-12-20"
FIRST_FIT = "2021-02-28"


@dataclass(frozen=True)
class SpellModel:
    """Two-state Gaussian HMM of market-wide funding. State 1 is the high-funding spell."""

    transition: np.ndarray
    mean: np.ndarray
    var: np.ndarray

    def filter(self, x: np.ndarray) -> np.ndarray:
        """P(high-funding spell on day t | x up to and including day t)."""
        belief, out = np.array([0.5, 0.5]), np.empty(len(x))
        for t, value in enumerate(x):
            if np.isfinite(value):
                density = np.exp(-0.5 * (value - self.mean) ** 2 / self.var) / np.sqrt(self.var)
                belief = belief * (density + 1e-12)
                belief = belief / belief.sum()
            out[t] = belief[1]
            belief = belief @ self.transition
        return out


def fit_spells(x: np.ndarray) -> SpellModel:
    """Maximum likelihood (EM), always from the same starting point, so there is no random seed."""
    x = x[np.isfinite(x)][:, None]
    model = GaussianHMM(
        2, covariance_type="diag", n_iter=60, tol=1e-3, min_covar=0.05, init_params="", params="tmc"
    )
    model.startprob_ = np.array([0.5, 0.5])
    model.transmat_ = np.array([[0.97, 0.03], [0.03, 0.97]])
    model.means_ = np.quantile(x, [0.10, 0.95]).reshape(-1, 1)
    model.covars_ = np.full((2, 1), x.var())
    model.fit(x)
    order = np.argsort(model.means_[:, 0])
    var = np.maximum(model.covars_.reshape(2, -1)[order, 0], 0.05)
    return SpellModel(model.transmat_[np.ix_(order, order)], model.means_[order, 0], var)


def universe(data: dict[str, pd.DataFrame], size: int = UNIVERSE) -> pd.DataFrame:
    """The most traded coins, by the smaller of coin and futures volume over the past month."""
    priced = data["perp"].notna() & data["spot"].notna()
    typical = np.minimum(
        data["perp_volume"].rolling(VOLUME_DAYS, min_periods=25).median(),
        data["spot_volume"].rolling(VOLUME_DAYS, min_periods=25).median(),
    )
    return (typical.rank(axis=1, ascending=False) <= size) & priced & (priced.cumsum() >= MIN_AGE)


def market_funding(funding: pd.DataFrame, held: pd.DataFrame, cash: pd.Series) -> pd.Series:
    """Average daily funding of the universe above the cost of capital, squashed by arcsinh."""
    average = (funding * 1e4).where(held).clip(*CLIP).mean(axis=1)
    return np.arcsinh((average - CAPITAL * cash * 1e4) / 2)


def targets(on: pd.DataFrame, cap: float = CAP, gross: float = GROSS) -> pd.DataFrame:
    """Equal positions in the chosen coins, as a share of capital."""
    each = np.minimum(cap, gross / on.sum(axis=1).replace(0, np.nan)).fillna(0.0)
    return on.astype(float).mul(each, axis=0)


def hold_while(
    signal: pd.DataFrame, enter: pd.Series, leave: pd.Series, held: pd.DataFrame
) -> pd.DataFrame:
    """Enter above one level, leave below a lower one. This is the simple rule without an HMM."""
    s, h = signal.to_numpy(), held.to_numpy()
    up, down = enter.to_numpy()[:, None], leave.to_numpy()[:, None]
    state, out = np.zeros(s.shape[1], bool), np.zeros(s.shape, bool)
    for t in range(len(s)):
        state = np.where(state, s[t] > down[t], s[t] > up[t]) & h[t]
        out[t] = state
    return pd.DataFrame(out, signal.index, signal.columns)


def backtest(
    target: pd.DataFrame,
    data: dict[str, pd.DataFrame],
    cash: pd.Series,
    cost: float = COST,
    lag: int = LAG,
) -> pd.DataFrame:
    """Daily profit as a share of capital, above cash. Idle money is taken to earn cash."""
    both = data["perp"].notna() & data["spot"].notna()
    # Value both legs at the same moment: a day with one price missing is carried to the next.
    spot = data["spot"].where(both).ffill().pct_change(fill_method=None).fillna(0).to_numpy()
    perp = data["perp"].where(both).ffill().pct_change(fill_method=None).fillna(0).to_numpy()
    funding = data["funding"].fillna(0.0).to_numpy()
    priced, rate = both.to_numpy(), cash.to_numpy()
    want = target.fillna(0.0).to_numpy()
    size, missing = np.zeros(want.shape[1]), np.zeros(want.shape[1], int)
    rows = []
    for t in range(len(want)):
        hedge = float(size @ (spot[t] - perp[t]))
        income = float(size @ ((1 + perp[t]) * funding[t]))
        charge = CAPITAL * size.sum() * rate[t]
        size = size * (1 + spot[t])
        missing = np.where(priced[t], 0, missing + 1)
        stuck = (missing >= STUCK_DAYS) & (size > 0)
        loss = STUCK_LOSS * size[stuck].sum()
        traded = size[stuck].sum()
        size = np.where(stuck, 0.0, size)
        if t >= lag:
            aim = want[t - lag]
            move = priced[t] & (((aim == 0) & (size > 0)) | (np.abs(aim - size) > BUFFER * aim))
            traded += np.abs(aim - size)[move].sum()
            size = np.where(move, aim, size)
        rows.append((hedge, income, charge, traded, loss, size.sum(), int((size > 0).sum())))
    names = ["hedge", "funding", "cash", "traded", "stuck", "size", "coins"]
    out = pd.DataFrame(rows, target.index, names)
    out["cost"] = cost * out.traded
    out["net"] = out.hedge + out.funding - out.cash - out.cost - out.stuck
    return out


def expected_income(
    x: pd.Series, income: pd.Series
) -> tuple[pd.Series, pd.Series, dict[pd.Timestamp, SpellModel]]:
    """Average daily income, in basis points above cash, expected over the next HORIZON days.

    Each state's income is averaged over past days, weighted by how likely the state was. The
    transition matrix then says how fast today's state is expected to fade. Refitted on past days.
    """
    dates = pd.date_range(FIRST_FIT, x.index[-1], freq=f"{REFIT_MONTHS}ME")
    expected, probability = pd.Series(np.nan, x.index), pd.Series(np.nan, x.index)
    models = {}
    for i, date in enumerate(dates):
        past = slice(FIRST_OBSERVATION, date)
        model = models[date] = fit_spells(x.loc[past].to_numpy())
        p = pd.Series(model.filter(x.to_numpy()), x.index)
        weight = np.column_stack([1 - p.loc[past], p.loc[past]])
        earned = income.loc[past].to_numpy()
        known = np.isfinite(earned)  # the exchange was once closed at midnight, so a day is missing
        ahead = (weight[known] * earned[known, None]).sum(0) / weight[known].sum(0)
        average = np.zeros(2)
        for _ in range(HORIZON):
            ahead = model.transition @ ahead
            average += ahead / HORIZON
        end = dates[i + 1] if i + 1 < len(dates) else x.index[-1]
        use = (x.index > date) & (x.index <= end)
        expected[use] = (average[0] * (1 - p) + average[1] * p)[use]
        probability[use] = p[use]
    return expected, probability, models


def coin_rule(data: dict[str, pd.DataFrame], cash: pd.Series, held: pd.DataFrame) -> pd.DataFrame:
    """No HMM: hold a coin when its two-week average funding is well above the cost of capital."""
    average = data["funding"].rolling(COIN_DAYS, min_periods=COIN_DAYS).mean()
    need = CAPITAL * cash
    return hold_while(average, need + 2 * COST / HORIZON, need, held)


def spell_strategy(data: dict[str, pd.DataFrame], cash: pd.Series) -> dict:
    """The coin rule, but only while the HMM expects market-wide income to repay the trades."""
    held = universe(data)
    x = market_funding(data["funding"], held, cash)
    income = 2 * np.sinh(x)  # back from arcsinh to basis points
    expected, probability, models = expected_income(x, income)
    paid = 2 * COST / HORIZON * 1e4  # basis points a day that repay getting in and out
    column = pd.DataFrame({"market": expected})
    always = pd.DataFrame(True, column.index, column.columns)
    zero = pd.Series(0.0, column.index)
    market_on = hold_while(column, zero + paid, zero, always)["market"]
    on = coin_rule(data, cash, held).mul(market_on, axis=0)
    return {"target": targets(on), "market_on": market_on, "probability": probability,
            "expected": expected, "models": models, "held": held}  # fmt: skip
