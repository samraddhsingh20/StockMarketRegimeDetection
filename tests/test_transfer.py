import numpy as np
import pandas as pd
import pytest

from regime_detection.allocation import load_assets
from regime_detection.experiment import ROOT
from regime_detection.paper import latest_signal, save_model
from regime_detection.transfer import (
    BORROW_SPREAD,
    Version,
    all_versions,
    control_exposures,
    exposures,
    fit_regime_model,
    fit_schedule,
    market_features,
    neighbours,
    simulate,
)


def test_plan_counts():
    versions = all_versions()
    assert len(set(versions)) == 28
    assert len(neighbours(Version(), versions)) == 1 + 1 + 2 + 1


def test_simulate_by_hand():
    idx = pd.bdate_range("2020-01-01", periods=5)
    asset = pd.Series([0.0, 0.0, 0.02, 0.01, -0.01], idx)
    cash = pd.Series(0.001, idx)
    target = pd.Series([1.5, 1.4, 0.0, 1.0, 1.0], idx)
    book = simulate(target, asset, cash)
    # Traded two days later; 1.4 is inside the band; a target of zero always closes the position.
    assert book["position"].tolist() == [0, 0, 1.5, 1.5, 0]
    expected = [0, 0, 1.5 * 0.019 - 0.5 * BORROW_SPREAD - 0.0015,
                1.5 * 0.009 - 0.5 * BORROW_SPREAD, -0.0015]
    np.testing.assert_allclose(book["excess"], expected)


@pytest.mark.parametrize("cut", ["1937-05-14", "1940-12-31"])
def test_future_data_cannot_change_past_exposure(cut):
    data = load_assets(ROOT / "data/us_1926_daily.csv")[:"1942"]
    versions = [v for v in all_versions() if v.trend_input and v.n_states == 2]

    def run(d):
        us = market_features(d["market"], d["cash"])
        other = market_features(d["Hlth"], d["cash"])
        models = fit_schedule(us, True, 2, 1936, 1942)
        return exposures(other, models, versions).join(control_exposures(other))

    changed = data.copy()
    later = changed.index > cut
    noise = np.random.default_rng(0).normal(0, 0.03, (later.sum(), 2))
    changed.loc[later, ["market", "Hlth"]] = noise
    a, b = run(data), run(changed)
    np.testing.assert_allclose(a[:cut], b[:cut], atol=1e-8)
    assert not np.allclose(a[a.index > cut], b[b.index > cut])


def test_paper_signal_matches_the_backtest_code(tmp_path):
    data = load_assets(ROOT / "data/us_1926_daily.csv")[:"1940"]
    version = Version(True, 2, "positive", False)
    feats = market_features(data["market"], data["cash"])
    model = fit_regime_model(feats, True, 2)
    save_model(model, version, "1940", tmp_path / "m.json")
    expected = exposures(feats, {1927: model, 1932: model, 1937: model}, [version])[version]
    for end in ("1933-03-15", "1937-11-01", "1940-12-31"):
        cut = data[:end]
        signal = latest_signal(cut["market"], cut["cash"], tmp_path / "m.json")
        assert signal["target"] == expected[:end].iloc[-1]
