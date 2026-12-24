"""Gaussian hidden Markov model: forward filter, Baum-Welch, and a fitted-model wrapper.

`baum_welch` is a from-scratch EM implementation written to be read. `RegimeHMM.fit` uses hmmlearn's
compiled Baum-Welch for speed; tests check that the two agree. hmmlearn only exposes smoothed and
Viterbi inference, both of which use future observations, so the causal `forward_filter` is ours.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from hmmlearn.hmm import GaussianHMM
from scipy.linalg import solve_triangular

logger = logging.getLogger(__name__)
logging.getLogger("hmmlearn").setLevel(logging.ERROR)


@dataclass(frozen=True)
class HMMParams:
    start: np.ndarray  # (K,)      P(S_1 = k)
    trans: np.ndarray  # (K, K)    P(S_t = j | S_{t-1} = i)
    means: np.ndarray  # (K, D)
    covs: np.ndarray  # (K, D, D)

    @property
    def n_states(self) -> int:
        return len(self.start)

    def reorder(self, order: np.ndarray) -> HMMParams:
        return HMMParams(
            self.start[order], self.trans[np.ix_(order, order)], self.means[order], self.covs[order]
        )


def log_gaussian(x: np.ndarray, params: HMMParams) -> np.ndarray:
    """log N(x_t; mu_k, Sigma_k) for every t and k, via Cholesky. Shape (T, K)."""
    n_dim = x.shape[1]
    out = np.empty((len(x), params.n_states))
    for k in range(params.n_states):
        chol = np.linalg.cholesky(params.covs[k])
        z = solve_triangular(chol, (x - params.means[k]).T, lower=True)
        log_det = 2 * np.log(np.diag(chol)).sum()
        out[:, k] = -0.5 * (n_dim * np.log(2 * np.pi) + log_det + (z**2).sum(axis=0))
    return out


def forward_filter(x: np.ndarray, params: HMMParams) -> tuple[np.ndarray, float]:
    """Filtered probabilities P(S_t = k | x_1..x_t) and the log-likelihood.

    Predict:  p_t = P(S_t | x_1..x_{t-1}) = alpha_{t-1} A
    Update:   alpha_t is proportional to p_t * N(x_t; mu, Sigma)
    The normalisers c_t = p(x_t | x_1..x_{t-1}) multiply up to the likelihood.
    """
    log_b = log_gaussian(x, params)
    # Subtracting the row maximum prevents underflow; it is added back into the likelihood.
    shift = log_b.max(axis=1)
    b = np.exp(log_b - shift[:, None])
    alpha = np.empty_like(b)
    scale = np.empty(len(x))
    predicted = params.start
    for t in range(len(x)):
        joint = predicted * b[t]
        scale[t] = joint.sum()
        alpha[t] = joint / scale[t]
        predicted = alpha[t] @ params.trans
    return alpha, float(np.log(scale).sum() + shift.sum())


def _e_step(x: np.ndarray, params: HMMParams) -> tuple[np.ndarray, np.ndarray, float]:
    """Smoothed state probabilities gamma (T, K) and summed transition counts xi (K, K)."""
    log_b = log_gaussian(x, params)
    shift = log_b.max(axis=1)
    b = np.exp(log_b - shift[:, None])
    n_obs = len(x)
    alpha, beta = np.empty_like(b), np.ones_like(b)
    scale = np.empty(n_obs)
    predicted = params.start
    for t in range(n_obs):
        joint = predicted * b[t]
        scale[t] = joint.sum()
        alpha[t] = joint / scale[t]
        predicted = alpha[t] @ params.trans
    for t in range(n_obs - 2, -1, -1):
        beta[t] = params.trans @ (b[t + 1] * beta[t + 1]) / scale[t + 1]
    gamma = alpha * beta
    xi = params.trans * (alpha[:-1].T @ (b[1:] * beta[1:] / scale[1:, None]))
    return gamma, xi, float(np.log(scale).sum() + shift.sum())


def baum_welch(
    x: np.ndarray, init: HMMParams, max_iter: int = 500, tol: float = 1e-6
) -> tuple[HMMParams, list[float]]:
    """Maximum-likelihood EM from a given starting point. Returns parameters and the LL path."""
    params, path = init, []
    for _ in range(max_iter):
        gamma, xi, log_lik = _e_step(x, params)
        path.append(log_lik)
        if len(path) > 1 and path[-1] - path[-2] < tol:
            break
        weight = gamma.sum(axis=0)
        means = (gamma.T @ x) / weight[:, None]
        covs = np.empty_like(params.covs)
        for k in range(params.n_states):
            d = x - means[k]
            covs[k] = (gamma[:, k, None] * d).T @ d / weight[k]
        params = HMMParams(gamma[0], xi / xi.sum(axis=1, keepdims=True), means, covs)
    return params, path


class RegimeHMM:
    """Fits on training data only and labels states from calmest (0) to most volatile (K-1)."""

    def __init__(
        self,
        n_states: int = 2,
        covariance_type: str = "full",
        n_init: int = 5,
        max_iter: int = 500,
        tol: float = 1e-4,
        random_state: int = 42,
    ):
        self.n_states = n_states
        self.covariance_type = covariance_type
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def fit(self, x: np.ndarray, return_column: int = 0) -> RegimeHMM:
        self.mean_, self.std_ = x.mean(axis=0), x.std(axis=0)
        z = (x - self.mean_) / self.std_
        best, best_ll = None, -np.inf
        for i in range(self.n_init):
            model = GaussianHMM(
                n_components=self.n_states,
                covariance_type=self.covariance_type,
                n_iter=self.max_iter,
                tol=self.tol,
                random_state=self.random_state + i,
            )
            model.fit(z)
            log_lik = model.score(z)
            if not model.monitor_.converged:
                logger.warning("EM restart %d did not converge", i)
            if np.isfinite(log_lik) and log_lik > best_ll:
                best, best_ll = model, log_lik
        if best is None:
            raise RuntimeError("no EM restart produced a finite likelihood")
        params = HMMParams(best.startprob_, best.transmat_, best.means_, best.covars_)
        # EM is blind to state names, so fix them: ascending conditional variance of returns.
        order = np.argsort(params.covs[:, return_column, return_column])
        self.params_ = params.reorder(order)
        self.log_likelihood_ = best_ll
        return self

    def filter(self, x: np.ndarray) -> np.ndarray:
        """P(S_t | x_1..x_t): the only state estimate a trader could have had at time t."""
        return forward_filter((x - self.mean_) / self.std_, self.params_)[0]

    def bic(self, n_obs: int) -> float:
        k, d = self.n_states, self.params_.means.shape[1]
        cov = d * (d + 1) // 2 if self.covariance_type == "full" else d
        n_params = (k - 1) + k * (k - 1) + k * d + k * cov
        return n_params * np.log(n_obs) - 2 * self.log_likelihood_
