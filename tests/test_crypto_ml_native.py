"""The C++ engine must give the research code's numbers."""

import json

import numpy as np
import pandas as pd
import pytest
from test_crypto_ml import market

from crypto_ml import portfolio as pf
from crypto_ml.features import Bars, panel
from crypto_ml.live import LiveModel
from crypto_ml.native import Engine, compiler
from regime_detection.experiment import ROOT

pytestmark = pytest.mark.skipif(compiler() is None, reason="no C++ compiler")
MODELS = sorted((ROOT / "models").glob("trees_*.txt"))


def cut(bars: Bars, start: int, end: int) -> Bars:
    """Rows of every table but funding, which the engine releases day by day itself."""
    return Bars(**{k: v if k == "funding" else v.iloc[start:end] for k, v in vars(bars).items()})


def with_gaps(bars: Bars) -> Bars:
    """A late listing, a delisting, missing hours and unknown funding."""
    out = {k: v.copy() for k, v in vars(bars).items()}
    for name, table in out.items():
        if name == "funding":
            table.iloc[40:43, 5] = np.nan
            continue
        table.iloc[:300, 3] = np.nan
        table.iloc[1300:, 4] = np.nan
        table.iloc[1000:1003, 5] = np.nan
        table.iloc[1100:1140, 6] = np.nan
    return Bars(**out)


def test_engine_matches_every_research_input_with_gaps_in_the_data():
    bars = with_gaps(market(days=65))
    p = panel(bars, size=20)
    e, hours, done = Engine(bars.close.columns, 20), bars.close.index, 0
    assert e.columns == list(p.x.columns)
    for t in range(0, len(p.times), 7):
        end = hours.get_loc(p.times[t]) + 1
        e.push(cut(bars, done, end))
        done = end
        coin, ours = e.inputs()
        rows = p.time == t
        assert list(e.coins[coin]) == list(p.coins[p.coin[rows]])
        assert np.allclose(ours, p.x[rows].to_numpy(), atol=1e-5, rtol=1e-5, equal_nan=True)


def test_replay_gives_the_research_profit_and_live_timing_stays_close():
    bars = market(days=65)
    p = panel(bars, size=30)
    model = LiveModel(ROOT / "models")
    forecast = np.mean([b.predict(p.x) for b in model.boosters], axis=0)
    span = ("2023-02-10", "2023-02-28")
    want = pf.backtest(forecast, p, bars, *span)
    stop = want.index[-1] + pd.Timedelta(hours=4)

    def run(at_execution):
        e = Engine(bars.close.columns, 30)
        return e.replay(bars, {"2023-01-01": MODELS}, span[0], stop, at_execution)

    ours = run(True)
    assert ours.index.equals(want.index) and want.traded.sum() > 0.01
    for name in want.columns:
        assert np.allclose(ours[name], want[name], atol=1e-9), name
    live = run(False)
    assert live.net.sum() != ours.net.sum()
    assert live.traded.sum() == pytest.approx(ours.traded.sum(), rel=0.2)


def test_engine_matches_the_live_program_on_its_own_scale():
    bars = market(days=65)
    names = ["BTC", "kPEPE", *bars.close.columns[2:]]
    bars = Bars(**{k: v.set_axis(names, axis=1) for k, v in vars(bars).items()})
    model = LiveModel(ROOT / "models")
    model.facts["listed"] = {"BTC": "2022-06-01 00:00:00", "1000PEPE": "2022-12-01 05:00:00"}
    table, p = model.forecast(bars)
    e = Engine(bars.close.columns)
    e.load(MODELS)
    e.live_scale(model.facts)
    e.push(bars)
    _, ours = e.inputs(with_model=True)
    last = p.time == len(p.times) - 1
    assert np.allclose(ours, model.inputs(p)[last].to_numpy(), atol=1e-5, equal_nan=True)
    assert np.allclose(e.state()["forecast"][: len(p.coins)], table[-1], atol=1e-9)


def test_failures_become_python_errors(tmp_path):
    e = Engine(["BTC", "ETH"])
    with pytest.raises(RuntimeError, match="no model"):
        e.inputs(with_model=True)
    bad = tmp_path / "bad.txt"
    bad.write_text("tree\n")
    with pytest.raises(RuntimeError, match="cut short"):
        e.load([bad])
    bars = market(days=2)
    two = Bars(**{k: v.iloc[:, :2].set_axis(["BTC", "ETH"], axis=1) for k, v in vars(bars).items()})
    e.push(cut(two, 0, 5))
    with pytest.raises(RuntimeError, match="in order"):
        e.push(cut(two, 7, 9))


def test_recorded_parity_covers_every_decision():
    r = json.loads((ROOT / "reports/ml_engine.json").read_text())
    assert r["decisions"] > 6000 and r["inputs"] == r["rows"] * 108
    assert r["worst_forecast"] < 1e-3 and r["worst_position"] < 1e-3
