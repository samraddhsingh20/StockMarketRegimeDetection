import numpy as np
import pandas as pd
import pytest

from regime_detection import gaps as g

N = 260


def market(coins: int = 6, seed: int = 0) -> tuple[dict[str, pd.DataFrame], pd.Series]:
    rng = np.random.default_rng(seed)
    dates, names = pd.date_range("2023-01-01", periods=N), [f"C{i}" for i in range(coins)]

    def frame(x):
        return pd.DataFrame(x, dates, names)

    price = frame(np.exp(rng.normal(0, 0.05, (N, coins)).cumsum(0)))
    level = np.zeros((N, coins))
    for t in range(1, N):  # each coin's gap jumps now and then between -15, 0 and 15 bps a day
        new = rng.choice([-15.0, 0.0, 15.0], coins)
        level[t] = np.where(rng.random(coins) < 0.04, new, level[t - 1])
    gap = (level + rng.normal(0, 2, (N, coins))) / 1e4
    data = {"binance": price, "hyper": price * (1 + rng.normal(0, 2e-4, (N, coins))),
            "binance_funding": frame(gap), "hyper_funding": frame(np.zeros((N, coins))),
            "volume": frame(np.full((N, coins), 6e8))}  # fmt: skip
    return data, pd.Series(1e-4, dates)


REFITS = pd.DatetimeIndex(["2023-05-01", "2023-07-01"])


def test_hmm_finds_the_levels_and_the_strategy_earns():
    data, cash = market()
    s = g.strategy(data, cash, REFITS)
    level = np.sinh(s["models"][REFITS[0]].mean) * g.SQUASH
    assert level[-1] == pytest.approx(15, abs=5) and level[3] == pytest.approx(0, abs=1e-9)
    for side in s["side"].values():
        assert g.backtest(side, data, s["p"], cash).net.sum() > 0.01


def test_no_decision_uses_later_data():
    data, cash = market()
    whole = g.strategy(data, cash, REFITS)
    cut = 215
    changed = {k: v.copy() for k, v in data.items()}
    for v in changed.values():
        v.iloc[cut:] = v.iloc[cut:] * 3 + 0.01
    again = g.strategy(changed, cash, REFITS)
    for rule, side in whole["side"].items():
        assert np.array_equal(side[:cut], again["side"][rule][:cut])


def test_price_moves_cancel_and_the_gap_is_earned_on_the_right_side():
    data, cash = market(1)
    data["hyper"] = data["binance"]
    data["binance_funding"] = data["binance_funding"] * 0 + 1e-3
    p = g.prepare(data)
    for sign in (1.0, -1.0):
        b = g.backtest(np.full((N, 1), sign), data, p, cash * 0, cost_multiple=0.0)
        assert np.abs(b.hedge).max() < 1e-12
        assert (b.funding.iloc[2:] * sign > 0).all()


def test_a_trade_waits_a_day_and_pays_its_cost():
    data, cash = market(1)
    p = g.prepare(data)
    side = np.zeros((N, 1))
    side[100:110] = 1.0
    b = g.backtest(side, data, p, cash)
    assert b["size"].iloc[100] == 0 and b["size"].iloc[101] == pytest.approx(g.CAP)
    assert b.cost.iloc[101] == pytest.approx(g.CAP * 0.0020)
    assert b.traded.iloc[111] > 0 and b["size"].iloc[111] == 0


def test_a_contract_that_stops_trading_is_closed_at_a_loss():
    data, cash = market(1)
    data["hyper"].iloc[150:] = np.nan
    b = g.backtest(np.ones((N, 1)), data, g.prepare(data), cash)
    assert b["size"].iloc[-1] == 0
    assert b.cost.iloc[150:160].sum() > 0.5 * g.CAP * g.STUCK_LOSS


def test_plain_forecast_scales_by_past_data_only():
    data, cash = market()
    p = g.prepare(data)
    a = g.plain_forecast(p, REFITS).to_numpy()
    raw = p["gap"].ewm(halflife=g.HALF_LIFE, min_periods=7).mean().to_numpy()
    share = a[p["gap"].index.get_loc(REFITS[0])] / raw[p["gap"].index.get_loc(REFITS[0])]
    assert np.allclose(share, share[0]) and 0.2 < share[0] < 1.1
