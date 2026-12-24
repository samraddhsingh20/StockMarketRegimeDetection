import numpy as np
import pandas as pd
import pytest

from regime_detection.allocation import (
    Spec,
    all_specs,
    base_weights,
    load_assets,
    make_forecast,
    neighbours,
    simulate,
    target_weights,
)
from regime_detection.experiment import ROOT


@pytest.fixture(scope="module")
def data():
    return load_assets(ROOT / "data/multi_asset_daily.csv")


@pytest.fixture(scope="module")
def cov():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(40, 3, 12)) * np.array([0.01, 0.005, 0.02])[:, None]
    return a @ a.transpose(0, 2, 1) / 12


def test_risk_parity_equalises_risk_contributions(cov):
    w = base_weights(cov, "risk_parity")
    contribution = w * np.einsum("tij,tj->ti", cov, w)
    share = contribution / contribution.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(share, 1 / 3, atol=1e-6)


def test_min_variance_beats_random_long_only_portfolios(cov):
    w = base_weights(cov, "min_variance")
    assert (w >= 0).all() and np.allclose(w.sum(axis=1), 1)
    best = np.einsum("ti,tij,tj->t", w, cov, w)
    for r in np.random.default_rng(1).dirichlet(np.ones(3), 500):
        assert (best <= np.einsum("i,tij,j->t", r, cov, r) + 1e-15).all()


def test_plan_counts():
    hmm, control = all_specs()
    assert (len(set(hmm)), len(set(control))) == (384, 24)
    assert Spec() not in neighbours(Spec(), hmm)
    assert len(neighbours(Spec(), hmm)) == 2 + 1 + 1 + 2 + 3


def test_simulate_by_hand():
    idx = pd.bdate_range("2020-01-01", periods=3)
    d = pd.DataFrame({"stocks": [0.1, 0.02, -0.01], "cash": [0.001, 0.001, 0.001]}, index=idx)
    r = simulate(pd.DataFrame({"stocks": [1.5, 1.5, 1.5]}, index=idx), d)
    day2 = 1.5 * 0.02 - 0.5 * 0.001 - 0.5 * 0.005 / 252 - 1.5 * 5e-4
    np.testing.assert_allclose(r["net"].iloc[:2], [0.001, day2])
    # The drift from 1.5 is inside the band, so day 3 does not trade.
    assert r["turnover"].tolist() == [0, 1.5, 0]


@pytest.mark.parametrize("cut", ["2000-06-30", "2001-12-31"])
def test_future_data_cannot_change_past_weights(data, cut):
    spec = Spec(observations="returns+vix", vol_scale=True, trend=True, stress_cut=True, blend=True)
    short = data[:"2002"]

    def weights(d):
        return target_weights(d, spec, make_forecast(d, spec, "2000-01-01"))

    changed = short.copy()
    later = changed.index > cut
    noise = np.random.default_rng(0).normal(0, 0.03, (later.sum(), 3))
    changed.loc[later, ["stocks", "bonds", "gold"]] = noise
    changed.loc[later, "vix"] = 40 + 10 * noise[:, 0]
    a, b = weights(short), weights(changed)
    np.testing.assert_allclose(a[:cut], b[:cut], atol=1e-9)
    assert not np.allclose(a[a.index > cut], b[b.index > cut])
