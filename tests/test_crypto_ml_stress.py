import sys
from pathlib import Path

import numpy as np
import pytest
from test_crypto_ml import market

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import ml_stress as st

from crypto_ml import portfolio as pf
from crypto_ml.features import panel
from crypto_ml.model import labels


def test_shuffled_labels_stay_in_their_hour_and_lose_their_meaning():
    bars = market(drift=0.0006)
    p = panel(bars, size=20)
    y = labels(p, bars)
    z = st.shuffled(p, y, 1)
    for t in (0, 50):
        rows = p.time == t
        assert np.array_equal(np.sort(y[rows]), np.sort(z[rows])) and not np.array_equal(y, z)
    ok = np.isfinite(y) & np.isfinite(z)
    assert st.skill(p, y, y).min() == pytest.approx(1)
    assert abs(np.corrcoef(y[ok], z[ok])[0, 1]) < 0.05


def test_newey_west_is_plain_least_squares_and_widens_for_related_errors():
    rng = np.random.default_rng(0)
    x = np.column_stack([np.ones(3000), rng.normal(size=3000)])
    e = rng.normal(size=3000)
    b, t = st.newey_west(x @ [0.1, 2.0] + e, x)
    assert np.allclose(b, np.linalg.lstsq(x, x @ [0.1, 2.0] + e, rcond=None)[0])
    assert t[0] == pytest.approx(b[0] * np.sqrt(3000), rel=0.1)
    slow = np.convolve(rng.normal(size=3009), np.ones(10) / np.sqrt(10), "valid")
    b, t = st.newey_west(0.1 + slow, x[:, :1], 30)
    assert abs(t[0]) < 0.5 * b[0] * np.sqrt(3000)


def test_luck_grows_with_the_number_of_trials():
    rng = np.random.default_rng(0)
    noise = rng.normal(size=(2000, 365))
    best = (noise.mean(1) / noise.std(1)).reshape(40, 50).max(1).mean() * np.sqrt(365)
    assert st.best_of(50, 365) == pytest.approx(best, rel=0.1)
    daily = rng.normal(0.1, 1, 1000)
    assert st.deflated(daily, 1000) < st.deflated(daily, 10)


def test_impact_costs_grow_faster_than_capital():
    bars = market(drift=0.0006)
    p = panel(bars, size=30)
    span = ("2023-02-15", "2023-03-10")
    signal = p.coin.astype(float)
    small, large = (
        pf.backtest(signal, p, bars, *span, impact=pf.impact_table(p, c)) for c in (1e5, 4e5)
    )
    free = pf.backtest(signal, p, bars, *span)
    assert np.allclose(large.cost - free.cost, 2 * (small.cost - free.cost))  # as a share
    assert (small.cost > free.cost).any() and np.allclose(small.traded, free.traded)
