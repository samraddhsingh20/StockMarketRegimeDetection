"""Frozen model for the paper-trading record in paper/."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .hmm import HMMParams, RegimeHMM
from .transfer import RegimeModel, Version, columns, market_features


def save_model(model: RegimeModel, version: Version, trained_to: str, path: Path) -> None:
    p = model.hmm.params_
    path.write_text(
        json.dumps(
            {
                "trained_to": trained_to,
                "trend_input": version.trend_input,
                "start": p.start.tolist(),
                "trans": p.trans.tolist(),
                "means": p.means.tolist(),
                "covs": p.covs.tolist(),
                "input_mean": model.hmm.mean_.tolist(),
                "input_std": model.hmm.std_.tolist(),
                "forward_mean": model.forward_mean.tolist(),
            },
            indent=2,
        )
        + "\n"
    )


def latest_signal(asset: pd.Series, cash: pd.Series, model_path: Path) -> dict[str, object]:
    """Target exposure at the last close: 1 if the forecast excess return is positive, else 0."""
    m = json.loads(model_path.read_text())
    hmm = RegimeHMM(len(m["start"]))
    hmm.params_ = HMMParams(*(np.array(m[k]) for k in ("start", "trans", "means", "covs")))
    hmm.mean_, hmm.std_ = np.array(m["input_mean"]), np.array(m["input_std"])
    features = market_features(asset, cash)
    probs = hmm.filter(features[columns(m["trend_input"])].to_numpy())[-1]
    forecast = float(probs @ np.array(m["forward_mean"]))
    return {
        "date": features.index[-1].date().isoformat(),
        **{f"p_regime_{k}": round(float(p), 4) for k, p in enumerate(probs)},
        "forecast": round(forecast, 5),
        "target": int(forecast > 0),
    }
