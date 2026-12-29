"""Funding gaps between two exchanges, traded on the forecast of an HMM fitted by Baum-Welch.

The same perpetual future trades on Binance and on Hyperliquid, and each exchange charges its own
funding fee. Short the one that pays the higher fee, long the other, and the coin's price cancels:
what is left is the gap between the two fees. Gaps come and go, and getting in and out costs money,
so the question is how much of today's gap will still be there over the next two weeks.

The HMM answers it. Its hidden states are levels of the gap, shared by all coins and mirrored around
zero, and its transition matrix says how fast each level fades. A plain moving average, scaled by
past data, is the forecast without an HMM. The strategy trades on the average of the two.

Frames are days by coins. A row holds what was known at that day's close, 00:00 UTC. A gap is in
basis points a day and is positive when Binance pays a short more than Hyperliquid does.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

DAYS = 365
STATES, SMOOTH = 7, 3  # hidden levels, and days averaged before the HMM sees the gap
HORIZON = 14  # days ahead that are forecast, and over which the gap must repay both trades
HALF_LIFE = 5  # days, for the plain moving average
SQUASH = 2.0  # basis points: the HMM sees arcsinh(gap / 2)
MIN_VOLUME, MIN_AGE = 1e7, 20  # dollars a day on Binance, and days with both prices
CAP, GROSS = 0.10, 1.0  # most in one coin and in total, per leg, as a share of capital
RESIZE = 0.5  # a position is resized only when it is this far from its target
COSTS = ((5e8, 0.0020), (5e7, 0.0030), (0.0, 0.0045))  # both legs of one trade, by Binance volume
STUCK_DAYS, STUCK_LOSS = 4, 0.01
CLIP = 150.0


@dataclass(frozen=True)
class GapModel:
    transition: np.ndarray
    mean: np.ndarray
    var: np.ndarray

    def filter(self, x: np.ndarray) -> np.ndarray:
        """P(state | data up to and including each day), for every coin at once."""
        days, coins = x.shape
        belief = np.full((coins, len(self.mean)), 1 / len(self.mean))
        out = np.empty((days, coins, len(self.mean)))
        for t in range(days):
            log = -0.5 * ((x[t][:, None] - self.mean) ** 2 / self.var + np.log(self.var))
            log = np.where(np.isnan(log), 0.0, log)  # a missing day teaches nothing
            belief = belief * np.exp(log - log.max(1, keepdims=True)) + 1e-12
            belief /= belief.sum(1, keepdims=True)
            out[t] = belief
            belief = belief @ self.transition
        return out


def fit(x: np.ndarray, states: int = STATES) -> GapModel:
    """Baum-Welch on every unbroken run of 20 days or more, each also used with its sign flipped."""
    runs = []
    for column in x.T:
        known = np.concatenate([[0], np.isfinite(column).astype(int), [0]])
        edges = np.flatnonzero(np.diff(known)).reshape(-1, 2)
        for a, b in edges[edges[:, 1] - edges[:, 0] >= 20]:
            runs += [column[a:b], -column[a:b]]
    z = np.concatenate(runs)[:, None]
    side = np.quantile(np.abs(z), np.linspace(0.5, 0.97, states // 2))
    model = GaussianHMM(states, "diag", n_iter=60, tol=5.0, init_params="", params="tmc",
                        min_covar=0.02, covars_prior=1e-2)  # fmt: skip
    leave = 0.08 / (states - 1)
    model.startprob_ = np.full(states, 1 / states)
    model.transmat_ = np.full((states, states), leave) + np.eye(states) * (0.92 - leave)
    model.means_ = np.r_[-side[::-1], 0, side][:, None]
    model.covars_ = np.full((states, 1), 0.5)
    model.fit(z, [len(r) for r in runs])
    order = np.argsort(model.means_[:, 0])
    a, m = model.transmat_[np.ix_(order, order)], model.means_[order, 0]
    v = model.covars_.reshape(states, -1)[order, 0]
    flip = slice(None, None, -1)
    return GapModel((a + a[flip, flip]) / 2, (m - m[flip]) / 2, np.maximum((v + v[flip]) / 2, 0.02))


def prepare(data: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    known = data["binance"].notna() & data["hyper"].notna()
    known &= data["binance_funding"].notna() & data["hyper_funding"].notna()
    gap = ((data["binance_funding"] - data["hyper_funding"]) * 1e4).where(known)
    volume = data["volume"].rolling(30, min_periods=20).median()
    tradable = known & (volume > MIN_VOLUME) & (known.cumsum() >= MIN_AGE)
    cost = np.select([volume > floor for floor, _ in COSTS[:-1]], [c for _, c in COSTS[:-1]],
                     COSTS[-1][1])  # fmt: skip
    return {"known": known, "gap": gap, "volume": volume, "tradable": tradable,
            "cost": pd.DataFrame(cost, gap.index, gap.columns)}  # fmt: skip


def hmm_forecast(p: dict, refits: pd.DatetimeIndex, states: int = STATES) -> tuple:
    """Average daily gap expected over the next HORIZON days. Refitted on the days before a date."""
    gap = p["gap"]
    x = np.arcsinh(gap.rolling(SMOOTH, min_periods=SMOOTH).mean() / SQUASH)
    out, models = np.full(gap.shape, np.nan), {}
    for i, date in enumerate(refits):
        past = gap.index < date
        usable = p["known"][past] & (p["volume"][past] > 1e6)
        model = models[date] = fit(x[past].where(usable).to_numpy(), states)
        belief = model.filter(x.to_numpy())
        seen = gap[past].clip(-CLIP, CLIP).to_numpy()
        ok = np.isfinite(seen)
        level = (belief[past][ok] * seen[ok][:, None]).sum(0) / belief[past][ok].sum(0)
        ahead = model.transition @ ((level - level[::-1]) / 2)
        average = np.zeros(states)
        for _ in range(HORIZON):  # a trade earns from the second day on
            ahead = model.transition @ ahead
            average += ahead / HORIZON
        end = refits[i + 1] if i + 1 < len(refits) else gap.index[-1] + pd.Timedelta(days=1)
        use = (gap.index >= date) & (gap.index < end)
        out[use] = belief[use] @ average
    return pd.DataFrame(out, gap.index, gap.columns).where(p["known"]), models


def plain_forecast(p: dict, refits: pd.DatetimeIndex) -> pd.DataFrame:
    """No HMM: a moving average of the gap, times the share of it that lasted in past data."""
    gap = p["gap"]
    average = gap.ewm(halflife=HALF_LIFE, min_periods=7).mean().where(p["known"])
    total = np.vstack([np.zeros(gap.shape[1]), np.nancumsum(gap.to_numpy(), 0)])
    later = np.full(gap.shape, np.nan)  # mean gap of days t+2 to t+HORIZON+1
    later[: -HORIZON - 1] = (total[HORIZON + 2 :] - total[2:-HORIZON]) / HORIZON
    out = np.full(gap.shape, np.nan)
    a, held = average.to_numpy(), p["tradable"].to_numpy()
    for date in refits:
        i = gap.index.get_loc(date)
        use = held[: i - HORIZON - 1]
        x, y = a[: i - HORIZON - 1][use], later[: i - HORIZON - 1][use]
        ok = np.isfinite(x) & np.isfinite(y)
        share = (x[ok] @ y[ok]) / (x[ok] @ x[ok]) if ok.sum() > 100 else 0.5
        out[i:] = a[i:] * share
    return pd.DataFrame(out, gap.index, gap.columns)


def directions(forecast: pd.DataFrame, p: dict, cash: pd.Series) -> np.ndarray:
    """+1 is short Binance and long Hyperliquid. Enter when the forecast repays both trades within
    HORIZON days and beats cash on the money tied up. Leave when its sign no longer agrees."""
    f = np.nan_to_num(forecast.to_numpy())
    enter = 2e4 * p["cost"].to_numpy() / HORIZON + 1e4 * cash.to_numpy()[:, None]
    held = p["tradable"].to_numpy()
    side, out = np.zeros(f.shape[1]), np.zeros(f.shape)
    for t in range(len(f)):
        new = np.where(np.abs(f[t]) > enter[t], np.sign(f[t]), 0.0)
        side = np.where((side != 0) & (side * f[t] > 0), side, new) * held[t]
        out[t] = side
    return out


def backtest(side: np.ndarray, data: dict, p: dict, cash: pd.Series,
             cost_multiple: float = 1.0, lag: int = 1) -> pd.DataFrame:  # fmt: skip
    """Daily profit as a share of capital, above cash. Decided at one close, traded `lag` later."""
    known = p["known"].to_numpy()
    move = {k: data[k].where(p["known"]).ffill().pct_change(fill_method=None).fillna(0).to_numpy()
            for k in ("binance", "hyper")}  # fmt: skip
    gap = (p["gap"] / 1e4).fillna(0).to_numpy()
    cost, rate = p["cost"].to_numpy(), cash.to_numpy()
    size, missing, rows = np.zeros(side.shape[1]), np.zeros(side.shape[1]), []
    for t in range(len(side)):
        hedge = size @ (move["hyper"][t] - move["binance"][t])
        income, charge = size @ gap[t], np.abs(size).sum() * rate[t]
        size = size * (1 + move["binance"][t])
        missing = np.where(known[t], 0, missing + 1)
        trade, stuck = np.zeros(len(size)), (missing >= STUCK_DAYS) & (size != 0)
        if t >= lag:
            want = side[t - lag]
            count = np.abs(want).sum()
            aim = want * min(CAP, GROSS / count) if count else want * 0.0
            wrong = ((aim == 0) & (size != 0)) | (np.sign(aim) != np.sign(size))
            wrong |= np.abs(aim - size) > RESIZE * np.abs(aim)
            trade = np.where(known[t] & wrong, aim - size, 0.0)
        trade = np.where(stuck, -size, trade)
        paid = cost_multiple * (np.abs(trade) @ cost[t]) + STUCK_LOSS * np.abs(size[stuck]).sum()
        size = size + trade
        rows.append((hedge, income, charge, paid, np.abs(trade).sum(), np.abs(size).sum(),
                     int((size != 0).sum())))  # fmt: skip
    names = ["hedge", "funding", "cash", "cost", "traded", "size", "coins"]
    out = pd.DataFrame(rows, data["binance"].index, names)
    out["net"] = out.hedge + out.funding - out.cash - out.cost
    return out


def strategy(data: dict, cash: pd.Series, refits: pd.DatetimeIndex) -> dict:
    """The three rules differ only in the forecast they trade on."""
    p = prepare(data)
    hmm, models = hmm_forecast(p, refits)
    plain = plain_forecast(p, refits)
    forecasts = {"HMM and average": (hmm + plain) / 2, "Average, no HMM": plain, "HMM alone": hmm}
    return {"p": p, "models": models, "forecasts": forecasts,
            "side": {k: directions(f, p, cash) for k, f in forecasts.items()}}  # fmt: skip
