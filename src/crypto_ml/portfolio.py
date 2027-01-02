"""From forecasts to positions, and from positions to profit after costs."""

import numpy as np
import pandas as pd

from .features import Bars, Panel
from .model import execution_price, funding_paid

RATE = 0.15  # share of the way to the target that is traded at each decision
CAP = 0.05  # most in one coin, as a share of capital
GROSS = 1.0  # longs plus shorts, as a share of capital
COSTS = ((5, 0.0007), (20, 0.0010), (np.inf, 0.0015))  # per trade, by volume rank
DELISTED = 0.02  # lost on a position whose prices stop
VOL_LIMITS = (0.02, 0.30)
MIN_COINS = 20
RISK_AVERSION = 60.0  # of the optimiser: how much a day's variance counts against a day's profit
TRADE_PENALTY = 4.0  # a forecast must be worth this many times the cost of acting on it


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


def optimal_positions(
    held: np.ndarray, signal: np.ndarray, p: Panel, t: int, cost: np.ndarray
) -> np.ndarray:
    """Positions with the best expected profit after risk and the cost of getting there.

    Maximises  profit'w - RISK_AVERSION / 2 * sum(variance * w^2) - TRADE_PENALTY * cost'|w - held|
    with zero net dollars and zero beta. For fixed prices of those two limits each coin has a closed
    form: move only as far as the last trade that still pays, and otherwise stay. The two prices are
    found by Newton steps.
    """
    vol = p.volatility[t]
    ok = p.tradable[t] & np.isfinite(signal) & (np.nan_to_num(vol) > 0.002)
    out = held * 0.5  # coins that left the universe are sold off in halves
    if ok.sum() < MIN_COINS:
        return out
    vol = np.clip(vol[ok], *VOL_LIMITS)
    profit = (signal[ok] - signal[ok].mean()) * vol
    risk = RISK_AVERSION * vol**2
    beta = np.nan_to_num(p.beta[t], nan=1.0)
    limits = np.column_stack([np.ones(ok.sum()), beta[ok]])
    others = np.array([out[~ok].sum(), out[~ok] @ beta[~ok]])
    old, pay = held[ok], TRADE_PENALTY * cost[ok]
    prices, new = np.zeros(2), held[ok].copy()
    for _ in range(60):
        best = (profit - limits @ prices) / risk
        up, down = best - pay / risk, best + pay / risk
        new = np.clip(np.where(up > old, up, np.where(down < old, down, old)), -CAP, CAP)
        error = limits.T @ new + others
        if np.abs(error).max() < 1e-3:
            break
        free = (new != old) & (np.abs(new) < CAP)
        slope = (limits[free] / risk[free, None]).T @ limits[free]
        slope += np.eye(2) * (0.02 * len(old) + 1e-3) / risk.mean()
        prices = prices + 0.7 * np.linalg.solve(slope, error)
    out[ok] = new * min(1.0, GROSS / max(np.abs(new).sum(), 1e-12))
    return out


def costs(p: Panel) -> np.ndarray:
    out = np.full(p.rank.shape, COSTS[-1][1])
    for limit, cost in reversed(COSTS[:-1]):
        out[p.rank <= limit] = cost
    return out


def impact_table(p: Panel, capital: float, strength: float = 1.0) -> np.ndarray:
    """The square-root law: a trade moves the price by a day's volatility times the square root of
    its share of a day's volume. Multiplied by a trade's share of capital to the power 1.5, this is
    its cost. A coin that left the universe keeps its last value."""
    volume = pd.DataFrame(p.table(np.exp(p.x["size"].to_numpy("float64")))).ffill().to_numpy()
    volatility = pd.DataFrame(p.volatility).ffill().to_numpy()
    return np.nan_to_num(strength * volatility * np.sqrt(capital / volume))


def backtest(forecast: np.ndarray, p: Panel, bars: Bars, start: str, end: str,
             cost_multiple: float = 1.0, lag: int = 0,
             cost: np.ndarray | None = None,
             optimise: bool = True,
             impact: np.ndarray | None = None) -> pd.DataFrame:  # fmt: skip
    """Profit in each four hours, as a share of capital that is not compounded.

    Decided at an hour, traded at the average price of the next one. Idle cash earns nothing, and a
    futures account needs no loan, so this is already a return above cash. `impact` is an extra cost
    that grows with the size of the trade. The optimiser is not told about it.
    """
    signal, cost = p.table(forecast), costs(p) if cost is None else cost
    price = execution_price(bars)[p.coins].reindex(p.times).to_numpy()
    funding = funding_paid(p, bars)
    first = p.times.searchsorted(pd.Timestamp(start))
    last = min(p.times.searchsorted(pd.Timestamp(end) + pd.Timedelta(days=1)), len(p.times) - 1)
    held, rows = np.zeros(len(p.coins)), []
    for t in range(first, last):
        priced = np.isfinite(price[t])
        if optimise:
            wanted = optimal_positions(held, signal[t - lag], p, t, cost[t])
        else:
            wanted = next_positions(held, signal[t - lag], p, t)
        trade = np.where(priced, wanted - held, 0.0)
        held = held + trade
        paid = cost_multiple * np.abs(trade) @ cost[t]
        if impact is not None:
            paid += np.abs(trade) ** 1.5 @ impact[t]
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
