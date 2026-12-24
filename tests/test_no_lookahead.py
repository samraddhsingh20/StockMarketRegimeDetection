"""The tests that matter most: tomorrow's data must not be able to change today's signal."""

import numpy as np
import pandas as pd
import pytest
from hmmlearn.hmm import GaussianHMM

from regime_detection.data import build_features
from regime_detection.walkforward import walk_forward

ARGS = {"first_test_date": "2004-01-01", "refit": "YE", "n_init": 1}


@pytest.fixture(scope="module")
def prices():
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2000-01-03", "2006-12-29")
    calm = (np.arange(len(idx)) // 150) % 3 != 2
    r = np.where(calm, rng.normal(5e-4, 0.006, len(idx)), rng.normal(-5e-4, 0.02, len(idx)))
    return pd.DataFrame({"asset": r, "cash": 0.0}, index=idx)


def signals(prices):
    return walk_forward(build_features(prices, 14), **ARGS).probabilities


@pytest.mark.parametrize("cut", ["2004-03-15", "2004-12-31", "2005-01-03", "2006-06-01"])
def test_changing_the_future_does_not_change_the_past(prices, cut):
    base = signals(prices)
    changed = prices.copy()
    future = changed.index > cut
    changed.loc[future, "asset"] = np.random.default_rng(9).normal(0, 0.05, future.sum())
    after = signals(changed)
    # The tolerance only absorbs last-bit rounding (about 1e-16) from multithreaded linear algebra.
    np.testing.assert_allclose(base[:cut], after[:cut], rtol=0, atol=1e-10)
    assert not np.allclose(base[base.index > cut], after[after.index > cut])


def test_the_original_viterbi_method_fails_the_same_check():
    """Documents the bug in the first version: decoding a whole window lets the future in."""
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, 1, 300), rng.normal(0, 1.6, 40), rng.normal(0, 3, 160)])
    m = GaussianHMM(2, "full")
    m.startprob_ = np.array([0.5, 0.5])
    m.transmat_ = np.array([[0.99, 0.01], [0.01, 0.99]])
    m.means_, m.covars_ = np.zeros((2, 1)), np.array([[[1.0]], [[9.0]]])
    whole = m.predict(x[:, None])
    as_it_happened = np.array([m.predict(x[: t + 1, None])[-1] for t in range(len(x))])
    assert (whole != as_it_happened).any()


def test_models_are_fitted_only_on_earlier_data(prices):
    result = walk_forward(build_features(prices, 14), **ARGS)
    assert [d.year for d in result.models] == [2003, 2004, 2005]
