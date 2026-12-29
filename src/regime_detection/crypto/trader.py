"""The paper-trading loop: value the book, decide, check the risk, trade, write it down.

It runs once a day. A second run on the same day changes nothing, so a retry is always safe.
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .execution import Fill, fill
from .feed import FeedError
from .simulate import orders
from .strategy import MAX_COIN, MAX_GROSS, MIN_AGE, UNIVERSE, Market, universe

START_EQUITY = 100_000.0
MAX_FALL = 0.25  # below the peak: everything is sold and the book stops until a person looks
MIN_COINS = 15  # fewer usable coins than this means the data is broken


@dataclass
class Book:
    """One simulated account."""

    equity: float = START_EQUITY
    peak: float = START_EQUITY
    units: dict[str, float] = field(default_factory=dict)
    marks: dict[str, float] = field(default_factory=dict)
    marked_at: str = ""
    traded_on: str = ""
    halted: str = ""

    @classmethod
    def load(cls, path: Path) -> "Book":
        return cls(**json.loads(path.read_text())) if path.exists() else cls()

    def save(self, path: Path) -> None:
        """Write to a side file first, so a crash cannot leave half a book."""
        side = path.with_suffix(".tmp")
        side.write_text(json.dumps(asdict(self), indent=1, sort_keys=True))
        side.replace(path)

    def value(self, prices: dict[str, float], funding: dict[str, float], now: str) -> dict:
        """Add the profit since the last mark. Funding is the sum of rates since then."""
        price = sum(u * (prices[c] - self.marks[c]) for c, u in self.units.items())
        paid = -sum(u * prices[c] * funding.get(c, 0.0) for c, u in self.units.items())
        self.equity += price + paid
        self.marks = {c: prices[c] for c in self.units}
        self.peak, self.marked_at = max(self.peak, self.equity), now
        return {"price": price, "funding": paid}

    def apply(self, done: Fill) -> float:
        """Take on a fill. Returns its cost against the middle price, fee included."""
        self.units[done.coin] = self.units.get(done.coin, 0.0) + done.units
        self.marks[done.coin] = done.middle
        if abs(self.units[done.coin] * done.middle) < 1e-6:
            del self.units[done.coin], self.marks[done.coin]
        cost = done.units * (done.price - done.middle) + done.fee
        self.equity -= cost
        return cost


def check_data(market: Market, today: pd.Timestamp) -> None:
    """Refuse to trade on stale, thin or impossible data."""
    last = market.close.index[-1]
    if last != today - pd.Timedelta(days=1):
        raise FeedError(f"last full day is {last.date()}, expected the day before {today.date()}")
    if (n := int(universe(market).iloc[-1].sum())) < MIN_COINS:
        raise FeedError(f"only {n} usable coins of {UNIVERSE}, with {MIN_AGE} days of history")
    if (market.close <= 0).any().any():
        raise FeedError("a price is zero or negative")


def check_target(target: pd.Series) -> None:
    """A second look at the limits, independent of the code that sets them."""
    if not np.isfinite(target).all():
        raise ValueError("a target is not a number")
    if target.abs().max() > MAX_COIN + 1e-9 or target.abs().sum() > MAX_GROSS + 1e-9:
        raise ValueError("a target breaks the position limits")


def trade(book: Book, target: pd.Series, prices: dict[str, float], books, today: str) -> list[dict]:
    """Move the account to its targets. `books(coin)` returns an order book."""
    if book.traded_on == today:
        return []
    if book.equity < (1 - MAX_FALL) * book.peak:
        book.halted = (
            book.halted or f"{today}: fell {1 - book.equity / book.peak:.0%} from its peak"
        )
    if book.halted:
        target = target * 0.0
    check_target(target)
    coins = sorted((set(target.index) | set(book.units)) & set(prices))
    goal = target.reindex(coins, fill_value=0.0).to_numpy()
    held = np.array([book.units.get(c, 0.0) * prices[c] for c in coins]) / book.equity
    change = orders(held, goal, np.ones(len(coins), bool)) * book.equity
    rows = []
    for coin, dollars, aim in zip(coins, change, goal, strict=True):
        if dollars == 0:
            continue
        try:
            done = fill(coin, float(dollars), books(coin))
        except FeedError as error:
            rows.append({"day": today, "coin": coin, "wanted": dollars, "note": str(error)})
            continue
        if done is None:
            rows.append({"day": today, "coin": coin, "wanted": dollars, "note": "not filled"})
            continue
        if aim == 0 and coin in book.units:  # a full close must leave nothing behind
            left = book.units[coin] + done.units
            if abs(left * done.middle) < 1.0:
                done = Fill(coin, -book.units[coin], done.price, done.middle, done.fee)
        cost = book.apply(done)
        rows.append({"day": today, "coin": coin, "wanted": dollars, "units": done.units,
                     "price": done.price, "middle": done.middle, "cost": cost,
                     "slippage_bps": done.slippage_bps, "note": ""})  # fmt: skip
    book.traded_on = today
    return rows
