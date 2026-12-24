"""Walk-forward inference: every day's regime uses only data available at that day's close."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .hmm import RegimeHMM


@dataclass
class WalkForwardResult:
    probabilities: pd.DataFrame  # filtered P(state k), one row per test day
    models: dict[pd.Timestamp, RegimeHMM] = field(default_factory=dict)  # keyed by last train day


def walk_forward(
    features: pd.DataFrame,
    first_test_date: str,
    refit: str = "YE",
    train_window_years: int | None = None,
    **model_args,
) -> WalkForwardResult:
    """Refit at each period end, then filter forward through the next period.

    `first_test_date` must be the start of a refit period.
    """
    start = pd.Timestamp(first_test_date)
    period = features.index.to_period(refit.removesuffix("E"))
    blocks, models = [], {}
    for p in period[features.index >= start].unique():
        test = features[period == p]
        history = features[features.index < test.index[0]]
        train = history
        if train_window_years is not None:
            cutoff = test.index[0] - pd.DateOffset(years=train_window_years)
            train = history[history.index >= cutoff]
        model = RegimeHMM(**model_args).fit(train.to_numpy())
        # Run the filter through the training data so the test block starts from a warm state.
        through = pd.concat([train, test])
        probs = pd.DataFrame(model.filter(through.to_numpy()), index=through.index)
        blocks.append(probs.loc[test.index])
        models[train.index[-1]] = model
    return WalkForwardResult(pd.concat(blocks), models)
