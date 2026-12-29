import numpy as np
import pandas as pd

from regime_detection import futures as fut


def prices(days: int = 1500, markets: int = 4, seed: int = 0) -> pd.DataFrame:
    """Markets that switch between long up and down spells."""
    rng = np.random.default_rng(seed)
    state = np.ones((days, markets))
    for t in range(1, days):
        state[t] = np.where(rng.random(markets) < 0.01, -state[t - 1], state[t - 1])
    moves = 0.3 * state + rng.standard_normal((days, markets))
    index = pd.bdate_range("1975-01-01", periods=days)
    return pd.DataFrame(1000 + moves.cumsum(axis=0), index, list("abcd")[:markets])


def book(adjusted: pd.DataFrame, cost: float = 0.0001) -> dict[str, pd.DataFrame]:
    return {
        "adjusted": adjusted,
        "price": adjusted,
        "rolled": pd.DataFrame(False, adjusted.index, adjusted.columns),
        "cost": pd.DataFrame({"cost": cost}, index=adjusted.columns),
    }


GROUPS = {"a": "x", "b": "x", "c": "y", "d": "y"}


def test_regimes_are_recovered_and_mirrored():
    a = prices(4000)
    model = fut.fit_regimes(fut.scaled_returns(a, fut.daily_vol(a)), clip=4)
    assert np.isclose(model.mean[0], -model.mean[1])
    assert 0.2 < model.mean[1] < 0.4
    assert 60 < 1 / (1 - model.transition[0, 0]) < 160


def test_baum_welch_never_lowers_the_likelihood():
    a = prices()
    x = fut.scaled_returns(a, fut.daily_vol(a)).to_numpy()
    model, last = fut.up_down_model(), -np.inf
    for _ in range(8):
        now = np.log(model.filter(x)[1]).sum()
        assert now >= last - 1e-8
        last, model = now, fut.baum_welch(x, model, 1, free_var=False)


def test_signal_ignores_the_future():
    a = prices(2600)
    changed = a.copy()
    changed.iloc[2300:] += 500
    one, two = (
        fut.regime_signal(fut.scaled_returns(p, fut.daily_vol(p)), 1980, 1984)[0]
        for p in (a, changed)
    )
    cut = a.index[2299]
    pd.testing.assert_frame_equal(one.loc[:cut], two.loc[:cut])
    assert not one.equals(two)


def test_position_earns_only_after_the_lag():
    a = prices(400)
    signal = pd.DataFrame(0.0, a.index, a.columns)
    signal.iloc[200:] = 1.0
    out = fut.backtest(signal, book(a, 0.0), GROUPS, cost_multiple=0, buffer=0)
    assert (out["gross"].iloc[: 200 + fut.LAG] == 0).all()
    assert out["gross"].iloc[200 + fut.LAG] != 0


def test_costs_scale_and_rolls_are_charged():
    a = prices(600)
    data = book(a)
    signal = fut.simple_trend(a, fut.daily_vol(a).notna())
    paid = [
        (lambda b: (b["gross"] - b["net"]).sum())(fut.backtest(signal, data, GROUPS, m))
        for m in (1, 2)
    ]
    assert np.isclose(paid[1], 2 * paid[0]) and paid[0] > 0
    data["rolled"] = data["rolled"].copy()
    data["rolled"].iloc[500] = True
    rolled = fut.backtest(signal, data, GROUPS)
    assert (rolled["gross"] - rolled["net"]).sum() > paid[0]
