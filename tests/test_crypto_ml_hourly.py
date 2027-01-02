"""The hourly strategy: its engine, its search for positions, its training and its accounts."""

import json
import sys
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from test_crypto_ml import market
from test_crypto_ml_live import FakeExchange
from test_crypto_ml_native import with_gaps

from crypto_ml import hourly
from crypto_ml import portfolio as pf
from crypto_ml.features import Bars, panel
from crypto_ml.model import labels
from crypto_ml.native import QuickEngine, compiler
from regime_detection.experiment import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
import ml_hourly_live

pytestmark = pytest.mark.skipif(compiler() is None, reason="no C++ compiler")
FILES = sorted((ROOT / "models/hourly").glob("trees_*.txt"))


def test_inputs_match_the_research_code_in_every_hour():
    bars = with_gaps(market(days=50))
    want, ours = panel(bars, step=1, size=20), hourly.collect(bars, 20)
    later = ours.time >= 24 * 30  # the research code starts one hour after a coin has its month
    ours = replace(ours, x=ours.x[later], time=ours.time[later], coin=ours.coin[later])
    assert list(ours.x.columns) == [c for c in want.x.columns if not c.endswith("_rank")]
    a, b = (list(zip(p.times[p.time], p.coins[p.coin], strict=True)) for p in (want, ours))
    order = pd.Series(range(len(b)), index=pd.MultiIndex.from_tuples(b))
    assert len(a) == len(b) and set(a) == set(b)
    x = ours.x.iloc[order.loc[a].to_numpy()].to_numpy()
    assert np.allclose(x, want.x[ours.x.columns], atol=1e-5, rtol=1e-5, equal_nan=True)


def test_positions_are_neutral_and_no_worse_than_the_first_search():
    rng, n = np.random.default_rng(5), 60
    bars = market(days=35)
    p = hourly.collect(bars, 30)
    shape = (1, n)
    p = replace(p, tradable=np.ones(shape, bool), volatility=rng.uniform(0.03, 0.09, shape),
                beta=rng.uniform(0.5, 1.5, shape), rank=np.arange(1.0, n + 1)[None])  # fmt: skip
    cost, held = pf.costs(p)[0], np.zeros(n)

    def value(w, signal, held):
        vol = p.volatility[0]
        gain = (signal - signal.mean()) * vol @ w - pf.RISK_AVERSION / 2 * vol**2 @ w**2
        return gain - pf.TRADE_PENALTY * cost @ np.abs(w - held)

    for _ in range(200):
        signal = rng.normal(0, 0.06, n)
        w = hourly.positions(held, signal, p, 0, cost)
        assert np.abs(w).max() <= pf.CAP and np.abs(w).sum() <= pf.GROSS + 1e-9
        if np.abs(w).sum() < 0.999:
            assert abs(w.sum()) < 1e-4 and abs(w @ p.beta[0]) < 1e-4
            old = pf.optimal_positions(held, signal, p, 0, cost)
            assert value(w, signal, held) > value(old, signal, held) - 2e-5
        held = w


def test_replay_agrees_with_the_python_accounts():
    bars = with_gaps(market(days=65))
    p = hourly.collect(bars, 30)
    weights = [0.3, 0.3, 0.2, 0.2]
    model = hourly.Model([hourly.lgb.Booster(model_file=str(f)) for f in FILES], weights)
    engine = QuickEngine(bars.close.columns, 30)
    engine.load(FILES, weights)
    forecast = np.concatenate([ahead for _, _, ahead, *_ in engine.hours(bars, forecast=True)])
    exact = model.predict(p.x)
    assert np.abs(forecast - exact).max() < 2e-4  # the engine rounds its leaves
    start, stop = pd.Timestamp("2023-02-10"), pd.Timestamp("2023-02-28")
    engine = QuickEngine(bars.close.columns, 30)
    ours = engine.replay(bars, {"2023-01-01": FILES}, start, stop, False, {"2023-01-01": weights})
    ours = ours.loc[ours.index < stop]
    want = hourly.backtest(forecast, p, bars, start, stop)
    assert ours.index.equals(want.index) and want.traded.sum() > 0.1
    # The search stops anywhere within its tolerance, so noise in the last digits can grow a little.
    for name in ("price", "funding", "cost", "net"):
        assert np.allclose(ours[name], want[name], atol=1e-4), name
    assert np.allclose(ours.traded, want.traded, atol=5e-3)
    assert ours.net.sum() == pytest.approx(want.net.sum(), abs=2e-4)
    # Without the rounding, a trade at the edge of not paying can differ, and the total hardly does.
    rough = hourly.backtest(exact, p, bars, start, stop)
    assert ours.net.sum() == pytest.approx(rough.net.sum(), abs=2e-3)


def test_a_model_knows_nothing_after_its_date(monkeypatch):
    monkeypatch.setattr(hourly, "TREES", 3)
    monkeypatch.setattr(hourly, "SMALL", hourly.SMALL | {"min_data_in_leaf": 20})
    bars, date = market(days=60), pd.Timestamp("2023-02-15")

    def fitted(b):
        p = hourly.collect(b, 20)
        return hourly.fit(p, {h: labels(p, b, h) for h in hourly.HORIZONS}, date)

    later = Bars(**{k: v.copy() for k, v in vars(bars).items()})
    for name, table in vars(later).items():
        table.loc[table.index > date - pd.Timedelta(hours=0 if name != "funding" else -24)] *= 1.7
    a, b = fitted(bars), fitted(later)
    assert a.weights == b.weights
    for x, y in zip(a.boosters, b.boosters, strict=True):
        assert x.model_to_string() == y.model_to_string()


def test_a_saved_model_loads_as_it_was(tmp_path):
    boosters = [hourly.lgb.Booster(model_file=str(f)) for f in FILES]
    model = hourly.Model(boosters, [0.1, 0.2, 0.3, 0.4])
    model.save(tmp_path, "one")
    again = hourly.Model.load(tmp_path, "one")
    x = np.random.default_rng(1).normal(size=(50, 58))
    assert np.array_equal(model.predict(x), again.predict(x)) and again.weights == model.weights


def test_the_forward_test_gives_one_answer_however_often_it_wakes(tmp_path, monkeypatch):
    monkeypatch.setattr(ml_hourly_live, "MIN_READY", 30)
    monkeypatch.setattr(ml_hourly_live, "FROZEN", pd.Timestamp("2026-05-10 00:00"))
    facts = json.loads((ROOT / "models/live.json").read_text())
    model = hourly.Model.load(ROOT / "models/hourly", "trees")
    start = pd.Timestamp("2026-05-10 00:00")

    def run(name, wakes):
        exchange = FakeExchange(tmp_path / f"{name}_bars", coins=32)
        done = [ml_hourly_live.step(exchange, model, facts, tmp_path / name,
                                    start + pd.Timedelta(hours=h)) for h in wakes]  # fmt: skip
        return done, pd.read_csv(tmp_path / name / "hours.csv", index_col="hour", parse_dates=True)

    often, a = run("often", (0, 5, 6, 26))
    once, b = run("once", (0, 26))
    assert often == [0, 3, 0, 20] and once == [0, 23]
    assert list(a.index) == list(pd.date_range(start, periods=23, freq="h"))
    assert a.traded.sum() > 0
    assert np.allclose(a.net, b.net, atol=2e-5) and np.allclose(a.traded, b.traded, atol=2e-3)
