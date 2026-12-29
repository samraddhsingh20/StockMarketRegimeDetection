"""Trade a table of target weights: drifting positions, fees, spreads and funding."""

import numpy as np
import pandas as pd

from .strategy import Market

BUFFER = 0.5  # trade a coin only when it is half an average position away from its target
# Cost of each trade by volume rank: 5 bps exchange fee, the rest is spread and slippage.
COST_TIERS = ((5, 0.0007), (20, 0.0010), (np.inf, 0.0015))


def cost_rates(market: Market) -> pd.DataFrame:
    rank = market.volume.rolling(30, min_periods=20).median().rank(axis=1, ascending=False)
    out = pd.DataFrame(COST_TIERS[-1][1], rank.index, rank.columns)
    for limit, rate in reversed(COST_TIERS[:-1]):
        out = out.mask(rank <= limit, rate)
    return out


def orders(current: np.ndarray, target: np.ndarray, tradable: np.ndarray) -> np.ndarray:
    """Change in each position, as a share of equity. Shared with the paper-trading system."""
    wanted = target != 0
    typical = np.abs(target).sum() / max(wanted.sum(), 1)
    move = (np.abs(target - current) > BUFFER * typical) | (~wanted & (current != 0))
    return np.where(move & tradable, target - current, 0.0)


def simulate(
    target: pd.DataFrame, market: Market, cost_multiple: float = 1.0, lag: int = 1
) -> pd.DataFrame:
    """Daily profit as a share of equity. Decided at one close, traded `lag` closes later."""
    returns = market.returns
    alive = returns.notna().to_numpy()
    moves, fees = returns.fillna(0.0).to_numpy(), cost_rates(market).to_numpy() * cost_multiple
    funding = market.funding.fillna(0.0).to_numpy()
    want, held, rows = target.to_numpy(), np.zeros(target.shape[1]), []
    for t in range(len(want)):
        price, paid = float(held @ moves[t]), -float(held @ funding[t])
        held = held * (1 + moves[t]) / (1 + price + paid)
        gone = ~alive[t] & (held != 0)  # the contract ended: closed at its last price
        change = np.where(gone, -held, 0.0)
        if t >= lag:
            change = change + orders(held, want[t - lag], alive[t])
        fee = float(np.abs(change) @ fees[t])
        held = held + change
        rows.append((price, paid, fee, np.abs(change).sum(), np.abs(held).sum(), held.sum()))
    names = ["price", "funding", "cost", "traded", "gross", "net_position"]
    out = pd.DataFrame(rows, target.index, names)
    out["profit"] = out.price + out.funding - out.cost
    return out
