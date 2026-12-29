import numpy as np
import pandas as pd
import pytest

from regime_detection.crypto import strategy as s
from regime_detection.crypto.simulate import orders, simulate


@pytest.fixture(scope="module")
def market() -> s.Market:
    rng = np.random.default_rng(1)
    dates = pd.date_range("2017-10-01", "2019-06-30")
    names = [f"C{i}USDT" for i in range(12)]
    wild = (np.arange(len(dates)) // 60) % 2 == 1
    size = np.where(wild, 0.06, 0.02)[:, None]
    common = rng.normal(0, 0.02, (len(dates), 1))
    moves = common + size * rng.normal(0, 1, (len(dates), 12))
    close = pd.DataFrame(np.exp(moves.cumsum(0)), dates, names)
    volume = pd.DataFrame(1e8 * np.arange(1, 13), names).T
    volume = pd.DataFrame(np.repeat(volume.to_numpy(), len(dates), 0), dates, names)
    return s.Market(close, volume, pd.DataFrame(rng.normal(0, 3e-4, close.shape), dates, names))


@pytest.fixture(scope="module")
def models(market) -> s.Models:
    return s.fit_models(market, 2019)


def test_no_day_uses_later_prices(market, models):
    day = "2019-03-01"
    whole = s.target_weights(market, models)
    cut = market.until(day)
    alone = s.target_weights(cut, s.fit_models(cut, 2019))
    pd.testing.assert_frame_equal(whole.loc[:day], alone)
    assert alone.iloc[-1].abs().sum() > 0


def test_position_limits_hold(market, models):
    w = s.target_weights(market, models)
    assert w.abs().max().max() <= s.MAX_COIN + 1e-12
    assert w.abs().sum(axis=1).max() <= s.MAX_GROSS + 1e-12


def test_relative_strength_takes_no_view_when_all_coins_move_together(market, models):
    one = market.close["C0USDT"]
    same = s.Market(market.close.apply(lambda _: one), market.volume, market.funding)
    assert s.sleeves(same, models)["relative"].abs().max().max() < 1e-12


def test_stress_model_finds_the_wild_spells(market, models):
    p = s.stress_probability(market, models).loc["2018-07-01":]
    wild = pd.Series((np.arange(len(market.close)) // 60) % 2 == 1, market.close.index)
    assert ((p > 0.5) == wild.loc[p.index]).mean() > 0.9


def test_models_survive_saving(tmp_path, market, models):
    models.save(tmp_path / "models.json")
    again = s.target_weights(market, s.Models.load(tmp_path / "models.json"))
    pd.testing.assert_frame_equal(again, s.target_weights(market, models))


def test_profit_is_what_the_positions_earned(market):
    target = pd.DataFrame(0.0, market.close.index, market.close.columns)
    target.iloc[100:110, 0] = 0.5
    target.iloc[100:110, 1] = -0.5
    run = simulate(target, market, cost_multiple=0)
    first = run.index[102]  # decided on day 100, traded on day 101, first earns on day 102
    r = market.returns.loc[first]
    assert run.price.iloc[:102].abs().sum() == 0
    assert run.price.loc[first] == pytest.approx(0.5 * r.iloc[0] - 0.5 * r.iloc[1])
    f = market.funding.loc[first]
    assert run.funding.loc[first] == pytest.approx(-0.5 * f.iloc[0] + 0.5 * f.iloc[1])


def test_every_trade_is_charged(market):
    target = pd.DataFrame(0.0, market.close.index, market.close.columns)
    target.iloc[100:103, 11] = 0.5  # the most traded coin pays 7 basis points
    run = simulate(target, market)
    assert run.cost.iloc[101] == pytest.approx(0.5 * 0.0007)
    assert run.cost.iloc[104] > 0
    assert run.gross.iloc[104] == 0


def test_an_ended_contract_leaves_no_position(market):
    close = market.close.copy()
    close.iloc[300:, 0] = np.nan
    target = pd.DataFrame(0.0, close.index, close.columns)
    target.iloc[200:, 0] = 0.5
    run = simulate(target, s.Market(close, market.volume, market.funding))
    assert run.gross.iloc[299] > 0
    assert run.gross.iloc[300:].abs().sum() == 0


def test_orders_skip_small_changes_but_always_close():
    now, want = np.array([0.10, 0.10, 0.02]), np.array([0.11, 0.30, 0.0])
    change = orders(now, want, np.array([True, True, True]))
    assert change == pytest.approx([0.0, 0.2, -0.02])
    assert orders(now, want, np.array([True, False, True]))[1] == 0
