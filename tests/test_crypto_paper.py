import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import crypto_paper

from regime_detection.crypto import execution, strategy, trader
from regime_detection.crypto.feed import FeedError, Hyperliquid
from regime_detection.crypto.simulate import simulate

N, COINS = 260, 24


def make_market() -> strategy.Market:
    rng = np.random.default_rng(3)
    dates = pd.date_range("2026-01-01", periods=N)
    names = [f"C{i:02d}" for i in range(COINS)]
    moves = rng.normal(0, 0.02, (N, 1)) + rng.normal(0, 0.04, (N, COINS))
    close = pd.DataFrame(np.exp(moves.cumsum(0)), dates, names)
    volume = pd.DataFrame(5e7, dates, names) * np.arange(1, COINS + 1)
    return strategy.Market(close, volume, pd.DataFrame(1e-4, dates, names))


class Replay:
    """Plays stored days as if they were live. Order books are deep and have no spread."""

    def __init__(self, market):
        self.market, self.now = market, None

    def history(self, now, keep, days=200):
        return self.market.until(now.normalize() - pd.Timedelta(days=1))

    def coins(self):
        last = self.market.close.loc[: self.now - pd.Timedelta(days=1)].iloc[-1]
        return pd.DataFrame({"price": last, "volume": 1e9})

    def funding(self, coin, start_ms, end_ms):
        f = self.market.funding[coin]
        paid = pd.Series(f.to_numpy(), f.index + pd.Timedelta(days=1))
        start, end = pd.to_datetime(start_ms, unit="ms"), pd.to_datetime(end_ms, unit="ms")
        return paid[(paid.index >= start) & (paid.index <= end)]

    def book(self, coin):
        price = float(self.coins().loc[coin, "price"])
        return {"bids": [(price * (1 - 1e-12), 1e12)], "asks": [(price * (1 + 1e-12), 1e12)]}


def test_live_loop_earns_what_the_backtest_says(tmp_path, monkeypatch):
    market = make_market()
    models = strategy.fit_models(
        strategy.Market(*(f.set_axis(f.index - pd.Timedelta(days=3015)) for f in
                          (market.close, market.volume, market.funding))), 2018)  # fmt: skip
    monkeypatch.setattr(execution, "TAKER_FEE", 0.0)
    feed = Replay(market)
    first = 200
    for t in range(first, N):
        feed.now = market.close.index[t] + pd.Timedelta(days=1)
        crypto_paper.step(feed, tmp_path, feed.now, models)
    target = strategy.simple_weights(market)
    target.iloc[:first] = 0.0
    expected = simulate(target, market, cost_multiple=0, lag=0)["profit"].iloc[first + 1 :]
    live = pd.read_csv(tmp_path / "simple_equity.csv")["profit"].iloc[1:]
    assert len(live) == N - first - 1
    # Funding is paid on the value now, and in the backtest on the value a day before.
    assert np.abs(live.to_numpy() - expected.to_numpy()).max() < 5e-6
    assert np.abs(expected).max() > 1e-3


def test_second_run_on_a_day_changes_nothing(tmp_path):
    feed = Replay(make_market())
    feed.now = feed.market.close.index[-1] + pd.Timedelta(days=1)
    crypto_paper.step(feed, tmp_path, feed.now, strategy.Models())
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    crypto_paper.step(feed, tmp_path, feed.now + pd.Timedelta(hours=5), strategy.Models())
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}


def test_big_orders_pay_more_and_stop_at_the_limit():
    book = {"bids": [(99.9, 1e6)], "asks": [(100.1, 10), (100.3, 10), (102.0, 1e6)]}
    small, large = execution.fill("X", 500, book), execution.fill("X", 1e6, book)
    assert small.price == pytest.approx(100.1)
    assert large.units == 20
    assert large.price == pytest.approx(100.2)
    assert execution.fill("X", -500, book).units < 0


def test_a_large_loss_closes_everything_and_stops():
    book = trader.Book(equity=70_000, units={"A": 100.0}, marks={"A": 100.0})
    quote = {"bids": [(99.99, 1e6)], "asks": [(100.01, 1e6)]}
    target = pd.Series({"A": 0.1, "B": 0.1})
    trader.trade(book, target, {"A": 100.0, "B": 100.0}, lambda c: quote, "2026-01-01")
    assert book.halted and not book.units
    trader.trade(book, target, {"A": 100.0, "B": 100.0}, lambda c: quote, "2026-01-02")
    assert not book.units


def test_stale_or_thin_data_is_refused():
    market = make_market()
    after = market.close.index[-1] + pd.Timedelta(days=1)
    trader.check_data(market, after)
    with pytest.raises(FeedError):
        trader.check_data(market, after + pd.Timedelta(days=1))
    few = strategy.Market(*(f.iloc[:, :10] for f in (market.close, market.volume, market.funding)))
    with pytest.raises(FeedError):
        trader.check_data(few, after)


def test_targets_outside_the_limits_are_refused():
    with pytest.raises(ValueError):
        trader.check_target(pd.Series({"A": 0.3}))
    with pytest.raises(ValueError):
        trader.check_target(pd.Series({"A": float("nan")}))


def test_feed_leaves_out_the_unfinished_day_and_sorts_the_book(monkeypatch):
    day = 86_400_000
    feed = Hyperliquid(pause=0)
    rows = [{"t": i * day, "T": (i + 1) * day - 1, "c": "2", "v": "3"} for i in range(3)]
    monkeypatch.setattr(feed, "ask", lambda **_: rows)
    candles = feed.candles("X", 0, 2 * day)
    assert len(candles) == 2 and candles["volume"].iloc[0] == 6
    level = [{"px": "10", "sz": "1"}], [{"px": "11", "sz": "1"}]
    monkeypatch.setattr(feed, "ask", lambda **_: {"levels": level})
    assert feed.book("X")["bids"] == [(10.0, 1.0)]
