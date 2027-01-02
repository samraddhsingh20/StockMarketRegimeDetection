"""One four-hourly step of simulated trading on live prices. No account, no keys, no real orders.

Usage: python scripts/ml_live.py RECORD_DIR CACHE_DIR
"""

import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from crypto_ml import portfolio as pf
from crypto_ml.features import STEP
from crypto_ml.live import Feed, LiveModel, binance_name, check
from crypto_ml.native import shadow
from regime_detection.crypto.execution import Fill, fill
from regime_detection.crypto.feed import FeedError
from regime_detection.crypto.trader import MAX_FALL, START_EQUITY, Book
from regime_detection.experiment import ROOT

SMALLEST = 0.0005  # of equity: smaller changes are not worth an order
FILLS = ["time", "coin", "wanted", "units", "price", "middle", "cost", "slippage_bps", "note"]

SHADOW = ["forecast_gap", "position_gap", "microseconds", "note"]


def append(path: Path, rows: list[dict], columns: list[str]) -> None:
    if rows:
        table = pd.DataFrame(rows).reindex(columns=columns)
        table.to_csv(path, mode="a", header=not path.exists(), index=False, float_format="%.8g")


def check_limits(target: np.ndarray) -> None:
    """A second look at the limits, independent of the code that sets them."""
    if not np.isfinite(target).all():
        raise ValueError("a target is not a number")
    if np.abs(target).max() > pf.CAP * 1.5 or np.abs(target).sum() > pf.GROSS * 1.2:
        raise ValueError("a target breaks the position limits")


def trade(book: Book, target: pd.Series, prices: dict, feed: Feed, slot: str) -> list[dict]:
    rows = []
    for coin in sorted((set(target.index) | set(book.units)) & set(prices)):
        held = book.units.get(coin, 0.0) * prices[coin]
        dollars = target.get(coin, 0.0) * book.equity - held
        closing = coin in book.units and abs(target.get(coin, 0.0)) < SMALLEST
        if closing:
            dollars = -held
        elif abs(dollars) < SMALLEST * book.equity:
            continue
        row = {"time": slot, "coin": coin, "wanted": dollars}
        try:
            done = fill(coin, float(dollars), feed.book(coin))
        except FeedError as error:
            rows.append(row | {"note": str(error)})
            continue
        if done is None:
            rows.append(row | {"note": "not filled"})
            continue
        if closing and abs((book.units[coin] + done.units) * done.middle) < 1.0:
            done = Fill(coin, -book.units[coin], done.price, done.middle, done.fee)
        cost = book.apply(done)
        rows.append(row | {"units": done.units, "price": done.price, "middle": done.middle,
                           "cost": cost,
                           "slippage_bps": done.slippage_bps, "note": ""})  # fmt: skip
    return rows


def step(feed: Feed, model: LiveModel, folder: Path, now: pd.Timestamp) -> None:
    at = now.floor(f"{STEP}h")
    slot, book = str(at), Book.load(folder / "book.json")
    if book.traded_on == slot:
        print(slot, "is already recorded")
        return
    bars, _ = feed.market(at, set(book.units))
    table, p = model.forecast(bars)
    check(bars, p, at)
    compare(table, p)
    now = max(now, pd.Timestamp.now("UTC").tz_localize(None)) if feed.pause else now
    prices = feed.coins()["price"].to_dict()
    lost = [c for c in book.units if c not in prices]
    for coin in lost:  # it left the exchange: written off at its last mark, less the test's penalty
        book.equity -= pf.DELISTED * abs(book.units[coin] * book.marks[coin])
        del book.units[coin], book.marks[coin]
    before, rates = book.equity, {}
    for coin in book.units:
        since = pd.Timestamp(book.marked_at)
        paid = feed.funding(coin, int(since.timestamp() * 1000) + 1, int(now.timestamp() * 1000))
        rates[coin] = float(paid.sum())
    earned = book.value(prices, rates, now.isoformat())
    held = np.array([book.units.get(c, 0.0) * prices[c] / book.equity if c in prices else 0.0
                     for c in p.coins])  # fmt: skip
    if book.equity < (1 - MAX_FALL) * book.peak and not book.halted:
        book.halted = f"{slot}: fell {1 - book.equity / book.peak:.0%} from its peak"
    t = len(p.times) - 1
    wanted = pf.optimal_positions(held, table[t], p, t, pf.costs(p)[t])
    shadow = second_opinion(bars, p, model, table[t], held, wanted)
    wanted = wanted * 0.0 if book.halted else wanted
    check_limits(wanted)
    fills = trade(book, pd.Series(wanted, p.coins), prices, feed, slot)
    book.traded_on = slot
    size = {c: u * prices[c] / book.equity for c, u in book.units.items()}
    size = pd.Series(size, dtype=float)
    row = {"slot": slot, "traded_at": now.isoformat(), "equity": book.equity,
           "profit": book.equity / before - 1, "price": earned["price"],
           "funding": earned["funding"],
           "cost": sum(f.get("cost", 0.0) for f in fills), "orders": len(fills),
           "gross": size.abs().sum(), "net": size.sum(), "coins": len(size),
           "usable": int(p.tradable[t].sum()), "halted": book.halted}  # fmt: skip
    append(folder / "equity.csv", [row], list(row))
    append(folder / "fills.csv", fills, FILLS)
    forecasts = pd.DataFrame({"slot": slot, "coin": p.coins, "forecast": table[t]}).dropna()
    append(folder / "engine.csv", [{"slot": slot} | shadow], ["slot", *SHADOW])
    append(folder / "forecasts.csv", forecasts.round(5).to_dict("records"), list(forecasts))
    book.save(folder / "book.json")
    write_page(folder, book, size, now)
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})


def second_opinion(bars, p, model: LiveModel, forecast, held, wanted) -> dict:
    """The C++ engine takes the same decision from the same bars. It is recorded, never traded. It
    runs in its own process, so that not even a crash there can stop the program that trades."""
    pool = ProcessPoolExecutor(1, get_context("spawn"))
    try:
        facts = {k: model.facts[k] for k in ("size_by_rank", "listed")}
        job = pool.submit(shadow, bars, p.coins, model.files, facts, forecast, held, wanted)
        out = job.result(timeout=180) | {"note": ""}
    except Exception as error:  # whatever went wrong is written down
        out = {"note": f"{type(error).__name__}: {error}"[:200]}
    pool.shutdown(wait=False, cancel_futures=True)
    print("C++ engine:", out)
    return out


def compare(table: np.ndarray, p) -> None:
    """How close live forecasts are to those from the research data, on the days both cover."""
    path = ROOT / "models/research_forecasts.csv"
    research = pd.read_csv(path, parse_dates=["time"]).set_index(["time", "coin"])["forecast"]
    live = pd.DataFrame(table, p.times, [binance_name(c) for c in p.coins])
    live = live.rename_axis("time").rename_axis("coin", axis=1).stack()
    both = pd.concat([research, live], axis=1, join="inner").dropna()
    if len(both) > 50:
        a, b = both.iloc[:, 0], both.iloc[:, 1]
        print(f"live and research forecasts: {len(both)} pairs, correlation {a.corr(b):.3f}")


def write_page(folder: Path, book: Book, size: pd.Series, now: pd.Timestamp) -> None:
    """A page a person can read on GitHub."""
    log = pd.read_csv(folder / "equity.csv", parse_dates=["slot"])
    fills = pd.read_csv(folder / "fills.csv") if (folder / "fills.csv").exists() else pd.DataFrame()
    done = fills.dropna(subset=["units"]) if len(fills) else fills
    traded = (done["units"] * done["middle"]).abs().sum() if len(done) else 0.0
    each = f"{done['cost'].sum() / traded * 1e4:.1f} basis points" if traded else "-"
    lines = ["# Machine learning crypto strategy, paper trading", "",
             f"Updated {now:%d %B %Y, %H:%M} UTC. Live Hyperliquid prices, simulated money.", "",
             "| | |", "|---|---|",
             f"| Equity | ${book.equity:,.0f} from ${START_EQUITY:,.0f} |",
             f"| Return | {book.equity / START_EQUITY - 1:+.2%} |",
             f"| Running since | {log['slot'].iloc[0]:%d %B %Y, %H:%M} UTC, {len(log)} decisions |",
             f"| Trades | {len(done)}, at an average cost of {each} |",
             f"| Longs and shorts | {size[size > 0].sum():.0%} and {-size[size < 0].sum():.0%} |",
             f"| Status | {book.halted or 'running'} |", "",
             "## Positions", "", "| Coin | Share of equity |", "|---|---|"]  # fmt: skip
    lines += [f"| {c} | {s:+.2%} |" for c, s in size.sort_values(ascending=False).items()]
    (folder / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    record, cache = Path(sys.argv[1]), Path(sys.argv[2])
    record.mkdir(parents=True, exist_ok=True)
    started = pd.Timestamp.now("UTC").tz_localize(None)
    try:
        step(Feed(cache), LiveModel(ROOT / "models"), record, started)
    finally:  # the hourly version keeps its own record and cannot stop or change this one
        other = [sys.executable, ROOT / "scripts/ml_hourly_live.py", record / "hourly", cache]
        try:
            subprocess.run(other, timeout=1200, check=False)
        except Exception as error:
            print("hourly version:", error)
