import numpy as np
import pandas as pd
import pytest

from crypto_ml import portfolio as pf
from crypto_ml.features import Bars, hourly, panel
from crypto_ml.model import Trees, execution_price, labels, training_rows, walk_forward

COINS = 30


def market(seed: int = 0, drift: float = 0.0, days: int = 75) -> Bars:
    n = 24 * days
    rng = np.random.default_rng(seed)
    hours = pd.date_range("2023-01-01 01:00", periods=n, freq="h")
    names = ["BTC"] + [f"C{i}" for i in range(1, COINS)]

    def table(x):
        return pd.DataFrame(x, hours, names)

    move = rng.normal(0, 0.006, (n, COINS)) + rng.normal(0, 0.004, (n, 1))
    move += drift * np.sign(np.arange(COINS) - COINS / 2 + 0.5)
    close = np.exp(move.cumsum(0))
    open_ = close * np.exp(-move)
    dollars = rng.lognormal(12, 0.5, (n, COINS))
    dates = pd.date_range("2023-01-01", periods=days)
    return Bars(table(open_), table(np.maximum(open_, close) * 1.001),
                table(np.minimum(open_, close) * 0.999), table(close), table(dollars),
                table(move**2), table(np.sign(move) * dollars),
                pd.DataFrame(rng.normal(1e-4, 1e-4, (days, COINS)), dates, names))  # fmt: skip


def test_features_never_use_later_data():
    bars = market()
    cut = bars.close.index[24 * 50 + 7]
    rng = np.random.default_rng(1)
    changed = {}
    for name, table in vars(bars).items():
        table = table.copy()
        late = table.index >= cut.normalize() if name == "funding" else table.index > cut
        table[late] = table[late] * rng.uniform(0.5, 2, (late.sum(), table.shape[1]))
        changed[name] = table
    a, b = panel(bars, size=20), panel(Bars(**changed), size=20)
    old = a.times[a.time] <= cut
    new = b.times[b.time] <= cut
    assert old.sum() > 1000
    pd.testing.assert_frame_equal(a.x[old], b.x[new])


def test_live_window_gives_the_same_features_as_the_whole_history():
    """Live, there are 125 days of hourly bars and 45 days of 15-minute bars."""
    bars = market(days=150)
    whole = panel(bars, size=20)
    end = bars.close.index[-1]
    window = vars(bars.between(end - pd.Timedelta(days=125), end))
    for name in ("variance", "signed"):
        window[name] = window[name].copy()
        window[name].loc[: end - pd.Timedelta(days=45)] = np.nan
    recent = panel(Bars(**window), size=20)
    a, b = whole.x[whole.time == whole.time[-1]], recent.x[recent.time == recent.time[-1]]
    skip = ["age", "age_rank"]
    a, b = a.drop(columns=skip).to_numpy(), b.drop(columns=skip).to_numpy()
    assert np.allclose(a, b, atol=1e-3, equal_nan=True)


def test_hourly_bars_carry_the_time_they_end_and_need_four_quarters():
    quarters = pd.date_range("2023-01-01", periods=11, freq="15min")
    price = np.arange(1.0, 12.0)
    raw = pd.DataFrame({"open": price, "high": price + 1, "low": price - 0.5, "close": price + 0.5,
                        "volume": 2.0}, quarters)  # fmt: skip
    out = hourly(raw)
    assert list(out.index) == [pd.Timestamp("2023-01-01 01:00"), pd.Timestamp("2023-01-01 02:00")]
    assert out["close"].tolist() == [4.5, 8.5] and out["open"].tolist() == [1.0, 5.0]
    assert out["dollars"].iloc[0] == pytest.approx(2 * (1.5 + 2.5 + 3.5 + 4.5))


def test_training_labels_end_before_the_first_forecast():
    bars = market()
    p = panel(bars, size=20)
    date = p.times[-60]
    rows = training_rows(p, labels(p, bars), date)
    assert p.times[p.time[rows]].max() + pd.Timedelta(hours=24 + 1) < date


def test_label_is_the_move_after_execution_not_before():
    bars = market()
    p = panel(bars, size=20)
    price = execution_price(bars)
    t = p.times[10]
    hour = bars.close.index.get_loc(t) + 1
    average = (bars.open + bars.high + bars.low + bars.close).iloc[hour] / 4
    pd.testing.assert_series_equal(price.loc[t], average, check_names=False)


def test_target_has_no_net_dollars_or_market_exposure():
    rng = np.random.default_rng(0)
    vol, beta = rng.uniform(0.04, 0.08, 100), rng.uniform(0.5, 1.5, 100)
    w = pf.target(rng.normal(size=100), vol, beta)
    assert abs(w.sum()) < 1e-9 and abs(w @ beta) < 1e-9
    assert np.abs(w).max() <= pf.CAP and np.abs(w).sum() <= pf.GROSS + 1e-9


def test_known_winners_make_money_noise_pays_costs_and_doubling_costs_doubles_them():
    bars = market(drift=0.0006)
    p = panel(bars, size=COINS)
    span = ("2023-02-15", "2023-03-10")
    good = pf.backtest(p.coin.astype(float), p, bars, *span)
    assert good.net.sum() > 0.01
    twice = pf.backtest(p.coin.astype(float), p, bars, *span, cost_multiple=2.0)
    assert twice.cost.sum() == pytest.approx(2 * good.cost.sum())
    noise = np.random.default_rng(0).normal(size=len(p.time))
    still = market()
    assert pf.backtest(noise, panel(still, size=COINS), still, *span).cost.sum() > 0


def test_trees_learn_and_walk_forward_leaves_the_past_alone(monkeypatch):
    bars = market(drift=0.0006)
    p = panel(bars, size=COINS)
    y = labels(p, bars)
    out = walk_forward(p, y, "2023-03-01", "2023-03-10",
                       lambda: Trees((1,), 30, min_data_in_leaf=50, lambda_l2=1))  # fmt: skip
    used = np.isfinite(out)
    assert p.times[p.time[used]].min() >= pd.Timestamp("2023-03-01")
    ok = used & np.isfinite(y)
    assert np.corrcoef(out[ok], y[ok])[0, 1] > 0.1


def test_coins_that_never_make_the_list_do_not_shift_the_others():
    bars = market()
    bars.dollars["C3"] = 1.0
    p = panel(bars, size=20)
    assert "C3" not in p.coins and len(p.coins) < COINS
    row = 500
    price = np.log(execution_price(bars)[p.coins[p.coin[row]]])
    t = p.times[p.time[row]]
    move = price[t + pd.Timedelta(hours=24)] - price[t]
    same = p.time == p.time[row]
    raw = [np.log(execution_price(bars)[c]) for c in p.coins[p.coin[same]]]
    vol = p.volatility[p.time[row], p.coin[same]]
    scaled = np.array([s[t + pd.Timedelta(hours=24)] - s[t] for s in raw]) / vol
    want = move / p.volatility[p.time[row], p.coin[row]] - scaled.mean()
    assert labels(p, bars, funding=False)[row] == pytest.approx(np.clip(want, -5, 5))


def test_funding_paid_is_taken_off_the_label_of_the_coin_that_pays_it():
    bars = market()
    p = panel(bars, size=20)
    dear = bars.funding.copy() * 0
    coin = p.coins[p.coin[0]]
    dear[coin] = 0.02
    free = labels(p, bars, funding=False)
    paid = labels(p, Bars(**{**vars(bars), "funding": dear}))
    mine = (p.coins[p.coin] == coin) & np.isfinite(free) & (np.abs(free) < 4) & (np.abs(paid) < 4)
    vol = p.volatility[p.time[mine], p.coin[mine]]
    share = 1 - 1 / 20  # the average coin's label falls a little too
    assert np.allclose(free[mine] - paid[mine], 0.02 / vol * share, rtol=0.1)


def test_optimiser_is_neutral_stays_put_when_a_trade_cannot_pay_and_beats_the_plain_rule():
    bars = market(drift=0.0006)
    p = panel(bars, size=COINS)
    t, n = len(p.times) - 5, len(p.coins)
    signal = np.linspace(-0.3, 0.3, n)
    cost = np.full(n, 0.001)
    w = pf.optimal_positions(np.zeros(n), signal, p, t, cost)
    assert np.abs(w).sum() > 0.1 and abs(w.sum()) < 0.01 and np.abs(w).max() <= pf.CAP
    assert np.allclose(pf.optimal_positions(np.zeros(n), signal, p, t, cost * 100), 0)
    again = pf.optimal_positions(w, signal, p, t, cost)
    assert np.abs(again - w).sum() < 0.02  # nothing new was learned, so nothing is traded
    # No nearby neutral book has a better objective.
    vol = np.clip(p.volatility[t], *pf.VOL_LIMITS)

    def value(x):
        gain = ((signal - signal.mean()) * vol) @ x - pf.RISK_AVERSION / 2 * (vol**2 @ x**2)
        return gain - pf.TRADE_PENALTY * cost @ np.abs(x)

    rng = np.random.default_rng(0)
    b = np.column_stack([np.ones(n), np.nan_to_num(p.beta[t], nan=1.0)])
    for _ in range(200):
        step = rng.normal(0, 0.002, n)
        step -= b @ np.linalg.lstsq(b, step, rcond=None)[0]
        near = w + step
        if np.abs(near).max() <= pf.CAP and np.abs(near).sum() <= pf.GROSS:
            assert value(near) <= value(w) + 2e-5
