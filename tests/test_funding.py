import numpy as np
import pandas as pd
import pytest

from regime_detection import funding as f

N = 420


def market(n_coins: int = 4, seed: int = 0) -> tuple[dict[str, pd.DataFrame], pd.Series]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-11-01", periods=N)
    names = [f"C{i}" for i in range(n_coins)]
    spot = pd.DataFrame(np.exp(rng.normal(0, 0.05, (N, n_coins)).cumsum(0)), dates, names)
    hot = (np.arange(N) // 70) % 2 == 1
    level = np.where(hot, 2e-3, 0.0)[:, None] + rng.normal(0, 2e-4, (N, n_coins))
    data = {
        "spot": spot,
        "perp": spot * (1 + rng.normal(0, 1e-4, spot.shape)),
        "funding": pd.DataFrame(level, dates, names),
        "spot_volume": pd.DataFrame(1e8, dates, names),
        "perp_volume": pd.DataFrame(1e8, dates, names),
    }
    return data, pd.Series(1e-4, dates)


def test_hedged_position_earns_funding_not_price():
    data, cash = market()
    data["perp"] = data["spot"]
    data["funding"] = data["funding"] * 0 + 1e-3
    target = pd.DataFrame(0.1, data["spot"].index, data["spot"].columns)
    b = f.backtest(target, data, cash * 0, cost=0.0)
    assert np.abs(b.hedge).max() < 1e-12
    assert b.funding.iloc[-200:].mean() == pytest.approx(0.4 * 1e-3, rel=0.25)


def test_cash_is_charged_on_all_the_money_tied_up_and_both_trades_cost():
    data, cash = market(1)
    data["spot"] = data["spot"] * 0 + 1.0
    data["perp"], data["funding"] = data["spot"], data["funding"] * 0
    target = pd.DataFrame(0.0, data["spot"].index, data["spot"].columns)
    target.iloc[10:20] = 0.1
    b = f.backtest(target, data, cash)
    assert b.net.sum() == pytest.approx(-0.2 * f.COST - 10 * 0.1 * f.CAPITAL * 1e-4)


def test_a_missing_spot_price_does_not_leave_the_future_unhedged():
    data, cash = market(1)
    data["perp"] = data["spot"].copy()
    data["spot"] = data["spot"].copy()
    data["spot"].iloc[200] = np.nan
    target = pd.DataFrame(0.1, data["perp"].index, data["perp"].columns)
    b = f.backtest(target, data, cash)
    assert np.abs(b.hedge).max() < 1e-12
    assert b.traded.iloc[200] == 0


def test_a_coin_that_stops_trading_is_closed_at_a_loss():
    data, cash = market(1)
    for name in ("spot", "perp"):
        data[name] = data[name].copy()
        data[name].iloc[300:] = np.nan
    target = pd.DataFrame(0.1, data["perp"].index, data["perp"].columns)
    b = f.backtest(target, data, cash)
    assert b.stuck.sum() > 0
    assert b["size"].iloc[-1] == 0


def test_nothing_after_a_day_changes_the_position_on_that_day():
    data, cash = market()
    cut = 330
    full = f.spell_strategy(data, cash)
    changed = {k: v.copy() for k, v in data.items()}
    changed["funding"].iloc[cut:] *= -5
    changed["spot"].iloc[cut:] *= 3
    changed["perp_volume"].iloc[cut:] = 1.0
    again = f.spell_strategy(changed, cash)
    pd.testing.assert_frame_equal(full["target"].iloc[:cut], again["target"].iloc[:cut])


def test_finds_the_spells_even_with_a_missing_day():
    data, cash = market()
    data["spot"] = data["spot"].copy()
    data["spot"].iloc[100] = np.nan
    result = f.spell_strategy(data, cash)
    assert result["expected"].loc["2021-03-05":].notna().all()
    truth = pd.Series((np.arange(N) // 70) % 2 == 1, data["spot"].index).loc["2021-03-05":]
    assert (result["probability"].loc["2021-03-05":].gt(0.5) == truth).mean() > 0.95
