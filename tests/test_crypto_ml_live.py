import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_crypto_ml import market

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import ml_live

from crypto_ml import live
from crypto_ml.features import hourly, panel
from regime_detection.crypto.feed import FeedError


class FakeExchange(live.Feed):
    """Answers requests from made-up 15-minute bars, in the exchange's own format."""

    def __init__(self, cache, coins=70, days=135):
        super().__init__(cache, pause=0)
        rng = np.random.default_rng(2)
        self.index = pd.date_range("2026-01-01", periods=days * 96, freq="15min")
        self.asked = []
        self.data = {}
        for i in range(coins):
            move = rng.normal(0, 0.003, len(self.index))
            close = 10 * np.exp(move.cumsum())
            open_ = close * np.exp(-move)
            self.data["BTC" if i == 0 else f"C{i}"] = pd.DataFrame(
                {"open": open_, "high": np.maximum(open_, close), "low": np.minimum(open_, close),
                 "close": close, "volume": rng.lognormal(10, 0.3, len(self.index)) * (i + 1)},
                self.index)  # fmt: skip
        self.now = self.index[-1]

    def coins(self):
        return pd.DataFrame({c: {"price": d["close"].asof(self.now), "volume": 1e6}
                             for c, d in self.data.items()}).T  # fmt: skip

    def book(self, coin):
        price = self.coins().loc[coin, "price"]
        return {"bids": [(price * 0.9999, 1e9)], "asks": [(price * 1.0001, 1e9)]}

    def ask(self, **body):
        if body["type"] == "fundingHistory":
            hours = pd.date_range(pd.to_datetime(body["startTime"], unit="ms").ceil("h"),
                                  pd.to_datetime(body["endTime"], unit="ms"), freq="h")  # fmt: skip
            return [{"time": live.ms(h), "fundingRate": "0.00001"} for h in hours][:500]
        req = body["req"]
        self.asked.append(req)
        d = self.data[req["coin"]]
        if req["interval"] == "1h":
            how = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
            d = d.resample("1h").agg(how)
        size = live.LENGTH[req["interval"]]
        start, end = (pd.to_datetime(req[k], unit="ms") for k in ("startTime", "endTime"))
        d = d[(d.index >= start) & (d.index <= end)]
        return [{"t": live.ms(t), "T": live.ms(t + size) - 1, "o": str(r.open), "h": str(r.high),
                 "l": str(r.low), "c": str(r.close), "v": str(r.volume)}
                for t, r in d.iterrows()]  # fmt: skip


@pytest.fixture(scope="module")
def exchange(tmp_path_factory):
    return FakeExchange(tmp_path_factory.mktemp("cache"))


def test_live_tables_equal_the_research_ones_and_later_runs_ask_for_little(exchange):
    at = pd.Timestamp("2026-05-10 04:00")
    bars, _ = exchange.market(at, set())
    coin = "C5"
    want = hourly(exchange.data[coin].loc[: at - pd.Timedelta(minutes=15)]).loc[bars.close.index]
    recent = want.index > at - pd.Timedelta(days=44)
    for name in ("open", "high", "low", "close", "dollars", "variance", "signed"):
        got = getattr(bars, name)[coin][recent]
        assert np.allclose(got, want[name][recent], rtol=1e-6), name
    assert np.allclose(bars.close[coin], want["close"])
    assert bars.funding[coin].iloc[-2] == pytest.approx(24e-5)
    exchange.asked.clear()
    exchange.market(at + pd.Timedelta(hours=4), set())
    span = [r["endTime"] - r["startTime"] for r in exchange.asked]
    assert max(span) <= 4 * 3600 * 1000


def test_missing_bars_are_put_back_flat():
    index = pd.DatetimeIndex(["2026-01-01 00:00", "2026-01-01 00:45"])
    raw = pd.DataFrame({"open": [1.0, 2], "high": [1.5, 2], "low": [1.0, 2], "close": [1.2, 2],
                        "volume": [5.0, 6]}, index)  # fmt: skip
    out = live.whole(raw, "15m", pd.Timestamp("2026-01-01 01:00"))
    assert out["close"].tolist() == [1.2, 1.2, 1.2, 2] and out["volume"].tolist() == [5, 0, 0, 6]
    assert out["high"].tolist() == [1.5, 1.2, 1.2, 2]


def test_a_step_trades_once_records_it_and_keeps_its_limits(exchange, tmp_path):
    model = live.LiveModel(Path(__file__).parents[1] / "models")
    now = pd.Timestamp("2026-05-10 08:06")
    exchange.now = now
    ml_live.step(exchange, model, tmp_path, now)
    book = ml_live.Book.load(tmp_path / "book.json")
    value = {c: u * book.marks[c] / book.equity for c, u in book.units.items()}
    assert sum(map(abs, value.values())) <= 1.01 and abs(sum(value.values())) < 0.05
    ml_live.step(exchange, model, tmp_path, now + pd.Timedelta(minutes=30))
    assert len(pd.read_csv(tmp_path / "equity.csv")) == 1
    exchange.now = now + pd.Timedelta(hours=4)
    ml_live.step(exchange, model, tmp_path, exchange.now)
    log = pd.read_csv(tmp_path / "equity.csv")
    assert len(log) == 2 and "running" in (tmp_path / "README.md").read_text()
    moved = log["price"].iloc[1] + log["funding"].iloc[1] - log["cost"].iloc[1]
    assert log["equity"].iloc[1] - log["equity"].iloc[0] == pytest.approx(moved, abs=0.01)
    engine = pd.read_csv(tmp_path / "engine.csv")
    assert len(engine) == 2 and engine["note"].isna().all()
    assert engine["forecast_gap"].max() < 1e-6 and engine["position_gap"].max() < 1e-6


def test_a_broken_engine_is_written_down_and_trading_goes_on(exchange, tmp_path):
    model = live.LiveModel(Path(__file__).parents[1] / "models")
    model.files = [tmp_path / "missing.txt"]
    exchange.now = pd.Timestamp("2026-05-10 08:06")
    ml_live.step(exchange, model, tmp_path, exchange.now)
    assert "cannot open" in pd.read_csv(tmp_path / "engine.csv")["note"].iloc[0]
    assert len(pd.read_csv(tmp_path / "equity.csv")) == 1


def test_a_large_fall_closes_everything(exchange, tmp_path):
    now = exchange.now = pd.Timestamp("2026-05-10 16:05")
    price = exchange.coins().loc["C9", "price"]
    ml_live.Book(equity=70_000, peak=100_000, units={"C9": 10.0}, marks={"C9": price},
                 marked_at="2026-05-10T12:05:00").save(tmp_path / "book.json")  # fmt: skip
    ml_live.step(exchange, live.LiveModel(Path(__file__).parents[1] / "models"), tmp_path, now)
    book = ml_live.Book.load(tmp_path / "book.json")
    assert book.halted and not book.units


def test_stale_or_thin_data_is_refused():
    bars = market()
    p = panel(bars)
    with pytest.raises(FeedError, match="last decision time"):
        live.check(bars, p, p.times[-1] + pd.Timedelta(hours=4))
    with pytest.raises(FeedError, match="usable coins"):
        live.check(bars, p, p.times[-1])
