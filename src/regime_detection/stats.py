"""How sure can we be about a Sharpe ratio, and about the gap between two of them?"""

from __future__ import annotations

import numpy as np
from scipy.stats import kurtosis, norm, skew

from .data import TRADING_DAYS


def _sharpe_columns(x: np.ndarray) -> np.ndarray:
    sd = x.std(axis=0, ddof=1)
    # A series that never moves was in cash throughout, so it earned nothing above cash: zero.
    return np.where(sd > 0, x.mean(axis=0) / np.where(sd > 0, sd, 1.0), 0.0) * np.sqrt(TRADING_DAYS)


def stationary_bootstrap_indices(
    n: int, mean_block: float, rng: np.random.Generator
) -> np.ndarray:
    """One Politis-Romano resample: blocks of geometric length, wrapping around the end."""
    new_block = rng.random(n) < 1 / mean_block
    new_block[0] = True
    starts = rng.integers(0, n, size=n)
    position = np.arange(n)
    block_start = np.maximum.accumulate(np.where(new_block, position, 0))
    return (starts[block_start] + position - block_start) % n


def bootstrap_sharpe_gap(
    strategy: np.ndarray,
    benchmark: np.ndarray,
    reps: int,
    mean_block: float,
    seed: int,
    level: float = 95.0,
) -> dict[str, float]:
    """Intervals from resampling both series on the same days, which keeps their correlation."""
    rng = np.random.default_rng(seed)
    pair = np.column_stack([strategy, benchmark])
    draws = np.array(
        [
            _sharpe_columns(pair[stationary_bootstrap_indices(len(pair), mean_block, rng)])
            for _ in range(reps)
        ]
    )
    gap = draws[:, 0] - draws[:, 1]
    s, b = _sharpe_columns(pair)
    ends = [50 - level / 2, 50 + level / 2]
    low, high = np.percentile(gap, ends)
    s_low, s_high = np.percentile(draws[:, 0], ends)
    b_low, b_high = np.percentile(draws[:, 1], ends)
    return {
        "strategy_low": s_low,
        "strategy_high": s_high,
        "benchmark_low": b_low,
        "benchmark_high": b_high,
        "gap": s - b,
        "gap_low": low,
        "gap_high": high,
        "share_gap_positive": float((gap > 0).mean()),
        "share_ratio_at_least_1_5": float(((draws[:, 1] > 0) & (gap >= 0.5 * draws[:, 1])).mean()),
    }


def circular_shift_pvalue(position: np.ndarray, excess_asset: np.ndarray, cost: float) -> float:
    """Timing test: how often does the same position path, slid to other dates, do as well?

    Sliding keeps exposure, turnover and holding periods and destroys only the alignment with
    returns. Every shift of at least one month is used, so there is no Monte Carlo error.
    """
    n = len(position)

    def one(p: np.ndarray) -> float:
        trade = np.abs(np.diff(p, prepend=0.0))
        return float(_sharpe_columns((p * excess_asset - trade * cost)[:, None])[0])

    actual = one(position)
    shifted = np.array([one(np.roll(position, k)) for k in range(21, n - 20)])
    return float((1 + (shifted >= actual).sum()) / (1 + len(shifted)))


def deflated_sharpe(excess: np.ndarray, trial_sharpes: np.ndarray) -> dict[str, float]:
    """Probability that the true Sharpe is positive after picking the best of many trials.

    Bailey and Lopez de Prado (2014). The hurdle is the Sharpe expected from the best of N
    worthless strategies whose estimates spread as widely as the trials did. Counting correlated
    trials as independent makes the hurdle too high rather than too low.
    """
    n_trials = len(trial_sharpes)
    spread = np.std(trial_sharpes, ddof=1) / np.sqrt(TRADING_DAYS)
    gamma = np.euler_gamma
    hurdle = spread * (
        (1 - gamma) * norm.ppf(1 - 1 / n_trials) + gamma * norm.ppf(1 - 1 / (n_trials * np.e))
    )
    sr = excess.mean() / excess.std(ddof=1)
    noise = np.sqrt(
        (1 - skew(excess) * sr + (kurtosis(excess, fisher=False) - 1) / 4 * sr**2)
        / (len(excess) - 1)
    )
    return {
        "trials": n_trials,
        "hurdle_sharpe": float(hurdle * np.sqrt(TRADING_DAYS)),
        "probability": float(norm.cdf((sr - hurdle) / noise)),
    }
