import numpy as np
import pytest
from hmmlearn.hmm import GaussianHMM

from regime_detection.hmm import HMMParams, RegimeHMM, baum_welch, forward_filter

TRUE = HMMParams(
    start=np.array([0.5, 0.5]),
    trans=np.array([[0.98, 0.02], [0.05, 0.95]]),
    means=np.array([[0.05, -0.5], [-0.1, 1.5]]),
    covs=np.array([[[0.3, 0.05], [0.05, 0.2]], [[2.0, -0.3], [-0.3, 1.0]]]),
)


def simulate(n, seed=0):
    rng = np.random.default_rng(seed)
    s = np.zeros(n, dtype=int)
    for t in range(1, n):
        s[t] = rng.choice(2, p=TRUE.trans[s[t - 1]])
    chol = np.linalg.cholesky(TRUE.covs)
    x = TRUE.means[s] + np.einsum("tij,tj->ti", chol[s], rng.standard_normal((n, 2)))
    return x, s


@pytest.fixture(scope="module")
def sample():
    return simulate(4000)


def as_hmmlearn(p):
    m = GaussianHMM(2, "full")
    m.startprob_, m.transmat_, m.means_, m.covars_ = p.start, p.trans, p.means, p.covs
    return m


def test_filter_matches_brute_force_over_all_paths():
    x, _ = simulate(6, seed=3)
    # Enumerate all 2^6 state paths and add up their joint densities.
    from itertools import product

    from scipy.stats import multivariate_normal as mvn

    joint = np.zeros(2)
    for path in product(range(2), repeat=6):
        p = TRUE.start[path[0]]
        for t, k in enumerate(path):
            if t:
                p *= TRUE.trans[path[t - 1], k]
            p *= mvn.pdf(x[t], TRUE.means[k], TRUE.covs[k])
        joint[path[-1]] += p
    alpha, log_lik = forward_filter(x, TRUE)
    np.testing.assert_allclose(alpha[-1], joint / joint.sum(), rtol=1e-10)
    assert log_lik == pytest.approx(np.log(joint.sum()), rel=1e-10)


def test_filter_matches_hmmlearn_likelihood_and_final_posterior(sample):
    x, _ = sample
    alpha, log_lik = forward_filter(x, TRUE)
    ref_ll, ref_post = as_hmmlearn(TRUE).score_samples(x)
    assert log_lik == pytest.approx(ref_ll, rel=1e-10)
    # On the last day there is no future, so filtering and smoothing must coincide.
    np.testing.assert_allclose(alpha[-1], ref_post[-1], atol=1e-10)


def test_filter_survives_extreme_observation():
    x, _ = simulate(50)
    x[25] = [60.0, -60.0]
    alpha, log_lik = forward_filter(x, TRUE)
    assert np.isfinite(alpha).all() and np.isfinite(log_lik)
    np.testing.assert_allclose(alpha.sum(axis=1), 1)


def test_baum_welch_never_lowers_likelihood_and_matches_hmmlearn(sample):
    x, _ = sample
    init = HMMParams(
        np.array([0.6, 0.4]),
        np.array([[0.9, 0.1], [0.1, 0.9]]),
        np.array([[0.0, 0.0], [0.0, 1.0]]),
        np.stack([np.eye(2), np.eye(2)]),
    )
    ours, path = baum_welch(x, init, max_iter=60, tol=1e-8)
    assert np.diff(path).min() > -1e-8
    # Switch off hmmlearn's default covariance prior so that both maximise the plain likelihood.
    ref = GaussianHMM(
        2, "full", n_iter=len(path) + 20, tol=1e-8, init_params="", covars_prior=0, covars_weight=0
    )
    ref.startprob_, ref.transmat_, ref.means_, ref.covars_ = (
        init.start, init.trans, init.means, init.covs,
    )
    ref.fit(x)
    np.testing.assert_allclose(ours.trans, ref.transmat_, atol=1e-4)
    np.testing.assert_allclose(ours.means, ref.means_, atol=1e-4)
    np.testing.assert_allclose(ours.covs, ref.covars_, atol=1e-4)


def test_fit_recovers_known_regimes(sample):
    x, s = sample
    model = RegimeHMM(n_init=3).fit(x)
    np.testing.assert_allclose(model.params_.trans, TRUE.trans, atol=0.02)
    assert (model.filter(x).argmax(axis=1) == s).mean() > 0.95


def test_states_are_ordered_by_return_variance(sample):
    x, _ = sample
    for seed in range(4):
        p = RegimeHMM(n_init=1, random_state=seed).fit(x).params_
        assert p.covs[0, 0, 0] < p.covs[1, 0, 0]
