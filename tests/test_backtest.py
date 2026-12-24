import numpy as np
import pandas as pd
import pytest

from regime_detection.backtest import max_drawdown, run_backtest, sharpe, summarise
from regime_detection.data import build_features, load_prices
from regime_detection.experiment import ROOT, load_config, override, regime_target
from regime_detection.stats import (
    bootstrap_sharpe_gap,
    circular_shift_pvalue,
    deflated_sharpe,
    stationary_bootstrap_indices,
)

IDX = pd.bdate_range("2020-01-01", periods=5)
ASSET = pd.Series([0.01, -0.02, 0.03, 0.01, -0.01], index=IDX)
CASH = pd.Series(0.0001, index=IDX)


def test_hand_worked_example():
    target = pd.Series([1, 1, 0, 0, 1.0], index=IDX)
    r = run_backtest(target, ASSET, CASH, execution_lag=1, cost_bps=10)
    assert r["position"].tolist() == [0, 1, 1, 0, 0]
    expected = [0.0001, -0.02 - 0.001, 0.03, 0.0001 - 0.001, 0.0001]
    np.testing.assert_allclose(r["net"], expected)


def test_vectorised_result_equals_a_day_by_day_loop():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2010-01-01", periods=500)
    asset = pd.Series(rng.normal(0, 0.01, 500), idx)
    cash = pd.Series(rng.uniform(0, 2e-4, 500), idx)
    target = pd.Series(rng.random(500), idx)
    for lag in (1, 2):
        r = run_backtest(target, asset, cash, lag, 5)
        held, loop = 0.0, []
        for t in range(500):
            new = target.iloc[t - lag] if t >= lag else 0.0
            pnl = new * asset.iloc[t] + (1 - new) * cash.iloc[t]
            loop.append(pnl - abs(new - held) * 5e-4)
            held = new
        np.testing.assert_allclose(r["net"], loop, atol=1e-15)


def test_same_day_execution_is_refused():
    with pytest.raises(ValueError, match="execution_lag"):
        run_backtest(pd.Series(1.0, IDX), ASSET, CASH, execution_lag=0)


def test_always_in_cash_has_zero_excess_return():
    r = run_backtest(pd.Series(0.0, IDX), ASSET, CASH)
    assert (r["excess"] == 0).all()


def test_sharpe_does_not_change_with_constant_leverage():
    x = np.random.default_rng(0).normal(3e-4, 0.01, 1000)
    assert sharpe(0.6 * x) == pytest.approx(sharpe(x))


def test_drawdown_counts_a_loss_on_the_first_day():
    assert max_drawdown(pd.Series([-0.1, 0.05])) == pytest.approx(-0.1)


def test_summary_reports_exposure():
    assert summarise(run_backtest(pd.Series(1.0, IDX), ASSET, CASH))["exposure"] == 0.8


def test_regime_weights():
    p = pd.DataFrame([[0.9, 0.1], [0.2, 0.8]])
    assert regime_target(p, "hard", [1, 0]).tolist() == [1, 0]
    assert regime_target(p, "prob", [1, 0]).tolist() == [0.9, 0.2]


def test_bootstrap_blocks_are_consecutive_and_cover_the_sample():
    idx = stationary_bootstrap_indices(5000, 20, np.random.default_rng(0))
    assert idx.min() >= 0 and idx.max() < 5000
    assert ((np.diff(idx) % 5000) == 1).mean() == pytest.approx(0.95, abs=0.02)


def test_bootstrap_finds_no_gap_between_identical_series():
    x = np.random.default_rng(0).normal(3e-4, 0.01, 1000)
    out = bootstrap_sharpe_gap(x, x, reps=50, mean_block=10, seed=0)
    assert out["gap_low"] == out["gap_high"] == 0


def test_shift_test_detects_perfect_timing_and_not_noise():
    rng = np.random.default_rng(0)
    r = rng.normal(0, 0.01, 800)
    assert circular_shift_pvalue((r > 0).astype(float), r, 0.0) < 0.01
    assert circular_shift_pvalue((rng.random(800) > 0.5).astype(float), r, 0.0) > 0.05


def test_shipped_data_and_features():
    prices = load_prices(ROOT / "data/spy_tbill_daily.csv")
    assert len(prices) == 8467
    # Known facts: the two largest daily gains fell in October 2008.
    assert set(prices["asset"].nlargest(2).index.strftime("%Y-%m")) == {"2008-10"}
    f = build_features(prices, 14)
    assert f.index[0] == prices.index[13]


def test_override_rejects_typos():
    with pytest.raises(KeyError):
        override(load_config(), {"strategy.cost_bp": 1})


def test_deflated_sharpe_rejects_the_best_of_many_worthless_strategies():
    noise = np.random.default_rng(0).normal(0, 0.01, (300, 2500))
    trials = np.array([sharpe(x) for x in noise])
    best = noise[trials.argmax()]
    assert sharpe(best) > 0.7  # looks good on its own
    assert deflated_sharpe(best, trials)["probability"] < 0.9
    assert deflated_sharpe(best + 0.002, trials)["probability"] > 0.99
