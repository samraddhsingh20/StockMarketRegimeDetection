"""What is left of the hourly version on a small account, where the exchange sets a smallest order?

Usage: python scripts/ml_small_account.py DATA_DIR MODELS_DIR

The same forecasts, optimiser and costs, January 2024 to December 2026, with three limits added:
- only coins that Hyperliquid listed at that hour (`reports/hyperliquid_coins.csv`);
- an order is a whole number of the coin's lots;
- an order under $10 is not sent, unless it closes the position. The gap is left for a later hour.

Prices and funding are still Binance's. Nothing is chosen from what this shows.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from ml_build import load
from ml_develop import describe
from ml_stress import END, START

from crypto_ml import hourly
from crypto_ml import portfolio as pf
from crypto_ml.model import execution_price, funding_paid
from regime_detection.crypto.execution import MIN_ORDER
from regime_detection.experiment import ROOT

CAPITAL = [100, 200, 300, 500, 1_000, 2_000, 3_000, 5_000, 10_000, 30_000, 100_000]
STOP = pd.Timestamp(END) + pd.Timedelta(days=1)
T = {}  # tables shared with the worker processes


def listed(p) -> tuple[np.ndarray, np.ndarray]:
    """When each coin could be traded, and the size of its lot."""
    table = pd.read_csv(ROOT / "reports/hyperliquid_coins.csv", parse_dates=["first", "last"])
    table = table.drop_duplicates("binance").set_index("binance").reindex(p.coins)
    times = p.times.to_numpy()[:, None]
    open_ = (times >= table["first"].to_numpy()) & ~(times > table["last"].to_numpy())
    usual = np.ceil(np.log10(np.nanmedian(T["close"], axis=0)))  # a lot of 10 cents to a dollar
    return open_, 10.0 ** -table["decimals"].fillna(pd.Series(usual, p.coins)).clip(0, 5).to_numpy()


def orders(units, wanted, close, capital: float, lot) -> np.ndarray:
    """Units to trade for one unit of capital, as the exchange would take them."""
    change = np.round((wanted / close - units) * capital / lot) * lot
    small = np.abs(change) * close < MIN_ORDER
    leaving = (units != 0) & (np.abs(wanted) < np.abs(units) * close) & ~T["ok"]
    close_all = leaving & (np.abs(units) * close * capital < 2 * MIN_ORDER)
    return np.where(close_all, -units * capital, np.where(small, 0.0, change)) / capital


def account(case: tuple[str, float | None], start=START, stop=STOP) -> tuple[dict, pd.DataFrame]:
    """The loop of `hourly.backtest`, with the exchange's limits on each order."""
    where, capital = case
    p, close, price = T["p"], T["close"], T["price"]
    funding, signal, cost = T["funding"], T["signal"], T["cost"]
    if where == "Hyperliquid":
        p = replace(p, tradable=T["open"])
    first, last = (p.times.searchsorted(pd.Timestamp(t)) for t in (start, stop))
    units, before, rows = np.zeros(len(p.coins)), np.full(len(p.coins), np.nan), []
    sent, usable = 0, []
    for t in range(first, last):
        now = np.where(np.isfinite(close[t]), close[t], before)
        held = np.where(units == 0, 0.0, units * now)
        wanted = hourly.positions(held, signal[t], p, t, cost[t])
        can = np.isfinite(price[t]) & np.isfinite(close[t])
        T["ok"] = p.tradable[t]
        with np.errstate(invalid="ignore", divide="ignore"):
            change = ((wanted - held) / close[t] if capital is None
                      else orders(units, wanted, close[t], capital, T["lot"]))  # fmt: skip
        change = np.where(can, change, 0.0)
        paid = np.where(can, np.abs(change) * price[t], 0.0)
        units = np.where(np.isfinite(price[t]), units + change, 0.0)
        size = units * np.nan_to_num(price[t])
        moved = price[t + 1] - price[t]
        ended = (units != 0) & ~np.isfinite(moved)
        rows.append((np.where(units == 0, 0.0, units * np.nan_to_num(moved)).sum(),
                     -(size * funding[t]).sum(),
                     paid @ cost[t] + pf.DELISTED * np.abs(size[ended]).sum(), paid.sum(),
                     np.abs(size).sum(), size.sum(), int((np.abs(size) > 1e-4).sum())))  # fmt: skip
        before, sent = price[t], sent + int((change != 0).sum())
        usable.append(p.tradable[t].sum())
    names = ["price", "funding", "cost", "traded", "gross", "net_exposure", "coins"]
    b = pd.DataFrame(rows, p.times[first:last], names)
    b = b.assign(net=b.price + b.funding - b.cost)
    years = {str(y): pf.sharpe(pf.by_day(b.loc[str(y)]).net) for y in sorted(set(b.index.year))}
    return {"coins from": where, "capital": capital or np.inf} | describe(b) | years | {
        "orders_a_day": sent / len(b) * 24, "off_balance_pct": b.net_exposure.abs().mean() * 100,
        "usable": np.mean(usable)}, b  # fmt: skip


def prepare(bars, forecast, p) -> None:
    T.update(close=bars.close[p.coins].to_numpy(), cost=pf.costs(p),
             price=execution_price(bars)[p.coins].to_numpy(), funding=funding_paid(p, bars),
             signal=p.table(forecast), p=replace(p, x=None))  # fmt: skip
    open_, T["lot"] = listed(p)
    T["open"] = p.tradable & open_


def first_days(date: pd.Timestamp) -> dict:
    """The first 43 hours after starting with no positions, as the live test did."""
    row, b = account(("Hyperliquid", None), date, date + pd.Timedelta(hours=43))
    return {"start": date, "net_pct": b.net.sum() * 100, "gross_at_end": b.gross.iloc[-1]}


def run(cases: list) -> list[dict]:
    with ProcessPoolExecutor(4, get_context("fork")) as pool:
        rows = [row for row, _ in pool.map(account, cases)]
    print(pd.DataFrame(rows).round(2).T.to_string(), flush=True)
    return rows


if __name__ == "__main__":
    bars = load(Path(sys.argv[1])).between(None, STOP + pd.Timedelta(hours=1))
    folder = Path(sys.argv[2])
    p = hourly.collect(bars)
    prepare(bars, np.load(folder / f"forecast_{START}.npy"), p)
    rows = run([("all", None), ("Hyperliquid", None)] + [("Hyperliquid", c) for c in CAPITAL])
    with ProcessPoolExecutor(4, get_context("fork")) as pool:
        starts = pd.DataFrame(pool.map(first_days, pd.date_range(START, END, freq="5D")[:-1]))
    print(starts.describe().to_string(), flush=True)

    # The live program picks the 100 busiest coins among those listed, not among all of Binance's.
    names = pd.read_csv(ROOT / "reports/hyperliquid_coins.csv")["binance"]
    some = [c for c in bars.close.columns if c in set(names)]
    bars = replace(bars, **{k: v[some] for k, v in vars(bars).items()})
    p = hourly.collect(bars)
    prepare(bars, hourly.walk_forward(p, bars, START, END, folder)[0], p)
    own = run([("Hyperliquid", c) for c in (None, 1_000, 10_000)])
    rows += [r | {"coins from": "Hyperliquid, its 100 busiest"} for r in own]
    pd.DataFrame(rows).round(3).to_csv(ROOT / "reports/ml_small_account.csv", index=False)
