import numpy as np
import pandas as pd
import pytest

from regime_detection.experiment import ROOT
from regime_detection.momentum import (
    BAND,
    COST,
    Spec,
    cross_momentum,
    kelly_exposure,
    load_regions,
    momentum_features,
    regime_forecasts,
    simulate,
)

SPEC = Spec("all", 2)


def exposure(us: pd.DataFrame, target: pd.DataFrame) -> pd.Series:
    f = regime_forecasts(momentum_features(us), momentum_features(target), SPEC, 1932, 1939)
    return kelly_exposure(f)


@pytest.mark.parametrize("cut", ["1934-06-29", "1936-12-31", "1937-01-04"])
def test_future_data_cannot_change_past_exposure(cut):
    us = load_regions(ROOT / "data")["us"][:"1939"]
    before = exposure(us, us)
    changed = us.copy()
    after = changed.index > cut
    changed.loc[after] = np.random.default_rng(0).normal(0, 0.03, (after.sum(), 2))
    np.testing.assert_allclose(before[:cut], exposure(changed, changed)[:cut], atol=1e-10)


def test_simulate_by_hand():
    days = pd.bdate_range("2020-01-01", periods=5)
    target = pd.Series([1.0, 1.0 + BAND / 2, 0.0, 0.0, 0.0], days)
    factor = pd.Series([0.5, 0.5, 0.01, 0.02, 0.03], days)
    book = simulate(target, factor)
    # Decided at close 0, earns from day 2. The small change is skipped. The exit costs too.
    np.testing.assert_allclose(book["excess"], [0, 0, 0.01 - COST, 0.02, -COST])


def test_cross_momentum_buys_winners_and_ignores_the_future():
    days = pd.bdate_range("2010-01-01", periods=400)
    drift = np.linspace(-0.002, 0.002, 12)
    returns = pd.DataFrame(np.tile(drift, (400, 1)), days)
    factor = cross_momentum(returns)["momentum"]
    # Top four of twelve minus bottom four.
    np.testing.assert_allclose(factor, drift[-4:].mean() - drift[:4].mean())
    changed = returns.copy()
    changed.iloc[350:] = np.random.default_rng(0).normal(0, 0.02, (50, 12))
    again = cross_momentum(changed)["momentum"]
    np.testing.assert_allclose(again[: days[349]], factor[: days[349]])
