"""Forward test of the hourly version on live Hyperliquid prices. No account, no keys, no orders.

Usage: python scripts/ml_hourly_live.py RECORD_DIR CACHE_DIR

The model was frozen before the first hour recorded here. The program wakes every few hours and
takes the decisions of the hours since, each from the bars that had ended by then. Trades are filled
at the average price of the next hour, at the costs of the backtest. Rows are only ever added.
"""

import json
import sys
from pathlib import Path

import pandas as pd

from crypto_ml import portfolio as pf
from crypto_ml.features import STEP
from crypto_ml.hourly import Book, Model, backtest, collect
from crypto_ml.live import MIN_READY, Feed
from regime_detection.crypto.feed import FeedError
from regime_detection.experiment import ROOT

HOUR = pd.Timedelta(hours=1)
FROZEN = pd.Timestamp("2026-12-31 12:00")  # the model was committed before this hour


def read(path: Path) -> tuple[Book, pd.Timestamp | None]:
    if not path.exists():
        return Book(), None
    saved = json.loads(path.read_text())
    units, price = (pd.Series(saved[k], dtype=float) for k in ("units", "price"))
    return Book(units, price), pd.Timestamp(saved["next"])


def step(feed: Feed, model: Model, facts: dict, folder: Path, now: pd.Timestamp) -> int:
    """Records the hours that are new and whose profit is known. Gives their number."""
    folder.mkdir(parents=True, exist_ok=True)
    at = now.floor(f"{STEP}h")  # the bars that the four-hourly program has just downloaded
    book, first = read(folder / "book.json")
    first = FROZEN if first is None else max(first, FROZEN)
    stop = at - HOUR  # the last hour's trade has a price, and its profit needs one more
    if first >= stop:
        return 0
    bars, _ = feed.market(at, set(book.units.index))
    p = collect(bars, facts=facts)
    if bars.close.index[-1] != at or (ready := int(p.tradable[-1].sum())) < MIN_READY:
        raise FeedError(f"bars to {bars.close.index[-1]}, expected {at}, or too few coins")
    done = backtest(model.predict(p.x), p, bars, first, stop, book=book)
    path = folder / "hours.csv"
    done.rename_axis("hour").round(9).to_csv(path, mode="a", header=not path.exists())
    save(folder, book, stop)
    write_page(folder, ready)
    return len(done)


def save(folder: Path, book: Book, following: pd.Timestamp) -> None:
    text = {"next": str(following), "units": book.units.to_dict(), "price": book.price.to_dict()}
    (folder / "book.json").write_text(json.dumps(text, indent=1))


def write_page(folder: Path, ready: int) -> None:
    b = pd.read_csv(folder / "hours.csv", index_col="hour", parse_dates=True)
    days, last = pf.by_day(b), b.iloc[-1]
    sharpe = f"{pf.sharpe(days.net):.2f}" if len(days) > 60 else "too early to say"
    lines = ["# Hourly version, forward test", "",
             "Live Hyperliquid prices, simulated money, the costs of the backtest.", "",
             "| | |", "|---|---|", f"| Hours | {len(b)}, from {b.index[0]} to {b.index[-1]} UTC |",
             f"| Profit after costs | {b.net.sum():+.3%} of capital |",
             f"| Of that price moves, funding, costs | {b.price.sum():+.3%}, "
             f"{b.funding.sum():+.3%}, {-b.cost.sum():+.3%} |",
             f"| Longs plus shorts now | {last.gross:.0%} in {last.coins:.0f} coins |",
             f"| Coins that can be traded | {ready} |",
             f"| Sharpe | {sharpe} |"]  # fmt: skip
    (folder / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    record, cache = Path(sys.argv[1]), Path(sys.argv[2])
    live = json.loads((ROOT / "models/live.json").read_text())
    trees = Model.load(ROOT / "models/hourly", "trees")
    clock = pd.Timestamp.now("UTC").tz_localize(None)
    print("hourly version:", step(Feed(cache), trees, live, record, clock), "hours recorded")
