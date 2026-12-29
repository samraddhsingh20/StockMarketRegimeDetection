"""From forecasts to positions, and from positions to profit after costs."""

import numpy as np
import pandas as pd

from .features import Bars, Panel
from .model import execution_price

RATE = 0.15  # share of the way to the target that is traded at each decision
CAP = 0.05  # most in one coin, as a share of capital
GROSS = 1.0  # longs plus shorts, as a share of capital
COSTS = ((5, 0.0007), (20, 0.0010), (np.inf, 0.0015))  # per trade, by volume rank
DELISTED = 0.02  # lost on a position whose prices stop
VOL_LIMITS = (0.02, 0.30)
MIN_COINS = 20


def target(forecast: np.ndarray, volatility: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Long the best forecasts, short the worst. Net dollars and market exposure are zero."""
    z = (forecast - forecast.mean()) / (forecast.std() + 1e-9)
    risk = 1 / np.clip(volatility, *VOL_LIMITS)
    w = np.clip(z, -3, 3) * risk
    b = np.column_stack([np.ones(len(w)), np.nan_to_num(beta, nan=1.0)])
    weighted = risk[:, None] ** 2 * b
    w = w - weighted @ np.linalg.lstsq(b.T @ weighted, b.T @ w, rcond=None)[0]
    return np.clip(w / np.abs(w).sum() * GROSS, -CAP, CAP)


def next_positions(held: np.ndarray, signal: np.ndarray, p: Panel, t: int) -> np.ndarray:
    """Positions after the trades decided at time t. Coins that left the universe are sold off."""
    ok = p.tradable[t] & np.isfinite(signal) & np.isfinite(p.volatility[t])
    ok &= np.nan_to_num(p.volatility[t]) > 0.002
    aim = np.zeros(len(held))
    if ok.sum() >= MIN_COINS:
        aim[ok] = target(signal[ok], p.volatility[t][ok], p.beta[t][ok])
    rate = np.where(p.tradable[t], RATE, 0.5)
    return held + rate * (aim - held)


def costs(p: Panel) -> np.ndarray:
    out = np.full(p.rank.shape, COSTS[-1][1])
    for limit, cost in reversed(COSTS[:-1]):
        out[p.rank <= limit] = cost
    return out


def backtest(forecast: np.ndarray, p: Panel, bars: Bars, start: str, end: str,
             cost_multiple: float = 1.0, lag: int = 0,
             cost: np.ndarray | None = None) -> pd.DataFrame:  # fmt: skip
    """Profit in each four hours, as a share of capital that is not compounded.

    Decided at an hour, traded at the average price of the next one. Idle cash earns nothing, and a
    futures account needs no loan, so this is already a return above cash.
    """
    signal, cost = p.table(forecast), costs(p) if cost is None else cost
    price = execution_price(bars)[p.coins].reindex(p.times).to_numpy()
    hours = (p.times[1] - p.times[0]) / pd.Timedelta(hours=1)
    funding = bars.funding.reindex(columns=p.coins).reindex(p.times.normalize())
    funding = np.nan_to_num(funding.to_numpy() * hours / 24)
    first = p.times.searchsorted(pd.Timestamp(start))
    last = min(p.times.searchsorted(pd.Timestamp(end) + pd.Timedelta(days=1)), len(p.times) - 1)
    held, rows = np.zeros(len(p.coins)), []
    for t in range(first, last):
        priced = np.isfinite(price[t])
        wanted = next_positions(held, signal[t - lag], p, t)
        trade = np.where(priced, wanted - held, 0.0)
        held = held + trade
        paid = cost_multiple * np.abs(trade) @ cost[t]
        move = price[t + 1] / price[t] - 1
        ended = (held != 0) & ~np.isfinite(move)
        paid += DELISTED * np.abs(held[ended]).sum()
        move = np.nan_to_num(move)
        rows.append((held @ move, -held @ funding[t], paid, np.abs(trade).sum(),
                     np.abs(held).sum(), held.sum(), int((np.abs(held) > 1e-4).sum())))  # fmt: skip
        held = np.where(ended, 0.0, held * (1 + move))
    names = ["price", "funding", "cost", "traded", "gross", "net_exposure", "coins"]
    out = pd.DataFrame(rows, p.times[first:last], names)
    out["net"] = out.price + out.funding - out.cost
    return out


def by_day(b: pd.DataFrame) -> pd.DataFrame:
    how = dict.fromkeys(["price", "funding", "cost", "traded", "net"], "sum")
    return b.resample("D").agg(how | dict.fromkeys(["gross", "net_exposure", "coins"], "mean"))


def sharpe(daily: pd.Series, days: int = 1) -> float:
    """Yearly, from profits added up over blocks of `days`. Long blocks count slow swings."""
    x = daily.to_numpy()[len(daily) % days :].reshape(-1, days).sum(1)
    return float(x.mean() / x.std() * np.sqrt(365 / days)) if x.std() > 0 else 0.0
