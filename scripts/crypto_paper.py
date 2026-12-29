"""One daily step of paper trading on live prices. No account, no keys, no real orders.

Two books start with $100,000 each and see the same prices:
- `simple`: relative strength, carry and low volatility.
- `regime`: the same, plus both hidden Markov models. It failed its test, and runs so that the
  comparison goes on with data nobody has seen.

Usage: python scripts/crypto_paper.py FOLDER_FOR_THE_RECORD
"""

import sys
from pathlib import Path

import pandas as pd

from regime_detection.crypto.feed import Hyperliquid
from regime_detection.crypto.strategy import (
    Models,
    simple_weights,
    stress_probability,
    target_weights,
)
from regime_detection.crypto.trader import START_EQUITY, Book, check_data, trade
from regime_detection.experiment import ROOT

BOOKS = ("simple", "regime")
FILL_COLUMNS = ["day", "coin", "wanted", "units", "price", "middle", "cost", "slippage_bps", "note"]


def append(path: Path, rows: list[dict], columns: list[str]) -> None:
    if rows:
        table = pd.DataFrame(rows).reindex(columns=columns)
        table.to_csv(path, mode="a", header=not path.exists(), index=False, float_format="%.8g")


def step(feed, folder: Path, now: pd.Timestamp, models: Models) -> None:
    today = str(now.date())
    accounts = {name: Book.load(folder / f"{name}.json") for name in BOOKS}
    if all(a.traded_on == today for a in accounts.values()):
        print(f"{today} is already recorded")
        return
    held = set().union(*(a.units for a in accounts.values()))
    market = feed.history(now, held)
    check_data(market, now.normalize())
    weights = {"simple": simple_weights(market), "regime": target_weights(market, models)}
    stressed = float(stress_probability(market, models).iloc[-1])
    live = feed.coins()["price"]
    prices = live.to_dict()
    now_ms = int(now.timestamp() * 1000)
    rates = {}
    for coin in sorted(held & set(prices)):
        since = min(pd.Timestamp(a.marked_at) for a in accounts.values() if coin in a.units)
        paid = feed.funding(coin, int(since.timestamp() * 1000) + 1, now_ms)
        rates[coin] = float(paid.sum())
    for name, account in accounts.items():
        # A coin that left the exchange is valued at its last mark and written off the book.
        for coin in [c for c in account.units if c not in prices]:
            del account.units[coin], account.marks[coin]
        before = account.equity
        earned = account.value(prices, rates, now.isoformat())
        target = weights[name].iloc[-1]
        fills = trade(account, target[target != 0], prices, feed.book, today)
        size = {c: u * prices[c] / account.equity for c, u in account.units.items()}
        row = {"time": now.isoformat(), "equity": account.equity,
               "profit": account.equity / before - 1, "price": earned["price"],
               "funding": earned["funding"], "cost": sum(f.get("cost", 0) for f in fills),
               "gross": sum(map(abs, size.values())), "net": sum(size.values()),
               "coins": len(size), "stressed": stressed, "halted": account.halted}  # fmt: skip
        append(folder / f"{name}_equity.csv", [row], list(row))
        append(folder / f"{name}_fills.csv", fills, FILL_COLUMNS)
        account.save(folder / f"{name}.json")
        print(name, {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
    write_page(folder, accounts, prices, stressed, now)


def write_page(folder: Path, accounts, prices, stressed: float, now: pd.Timestamp) -> None:
    """A page a person can read on GitHub."""
    lines = ["# Crypto paper trading", "",
             f"Updated {now:%d %B %Y, %H:%M} UTC. Live Hyperliquid prices, simulated money, "
             f"${START_EQUITY:,.0f} to start.", "",
             f"Chance that the market is stressed: **{stressed:.0%}**", "",
             "| Book | Equity | Return | Days | Trades | Cost per trade | Status |",
             "|---|---|---|---|---|---|---|"]  # fmt: skip
    for name, account in accounts.items():
        days = len(pd.read_csv(folder / f"{name}_equity.csv"))
        path = folder / f"{name}_fills.csv"
        done = pd.read_csv(path).dropna(subset=["units"]) if path.exists() else pd.DataFrame()
        traded = (done["units"] * done["middle"]).abs().sum() if len(done) else 0
        each = f"{done['cost'].sum() / traded * 1e4:.1f} bps" if traded else "-"
        gain = f"{account.equity / START_EQUITY - 1:+.2%}"
        status = account.halted or "running"
        cells = (name, f"${account.equity:,.0f}", gain, days, len(done), each, status)
        lines.append("| " + " | ".join(map(str, cells)) + " |")
    for name, account in accounts.items():
        lines += ["", f"## Positions: {name}", "", "| Coin | Share of equity |", "|---|---|"]
        size = {c: u * prices[c] / account.equity for c, u in account.units.items()}
        lines += [f"| {c} | {s:+.1%} |" for c, s in sorted(size.items(), key=lambda x: -x[1])]
    (folder / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    fitted = Models.load(ROOT / "reports/crypto_models.json")
    step(Hyperliquid(), folder, pd.Timestamp.now("UTC").tz_localize(None), fitted)
