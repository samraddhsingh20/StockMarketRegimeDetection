"""One configuration in, one backtest out. Used by the command line, the reports and the tests."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .backtest import run_backtest
from .data import build_features, load_prices
from .walkforward import WalkForwardResult, walk_forward

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path = ROOT / "config.yaml") -> dict:
    return yaml.safe_load(Path(path).read_text())


def override(config: dict, changes: dict[str, object]) -> dict:
    """Copy a config with dotted-key changes, e.g. {"strategy.cost_bps": 10}."""
    out = copy.deepcopy(config)
    for key, value in changes.items():
        section, name = key.split(".")
        if name not in out[section]:
            raise KeyError(key)
        out[section][name] = value
    return out


def regime_target(probabilities: pd.DataFrame, weighting: str, regime_weights: list) -> pd.Series:
    weights = np.asarray(regime_weights, dtype=float)
    if len(weights) != probabilities.shape[1]:
        raise ValueError("need one weight per state")
    if weighting == "hard":
        values = weights[probabilities.to_numpy().argmax(axis=1)]
    elif weighting == "prob":
        values = probabilities.to_numpy() @ weights
    else:
        raise ValueError(f"unknown weighting: {weighting}")
    return pd.Series(values, index=probabilities.index)


def run_walk_forward(config: dict, prices: pd.DataFrame | None = None) -> WalkForwardResult:
    prices = load_prices(ROOT / config["data"]["path"]) if prices is None else prices
    feats = build_features(prices, config["features"]["volatility_window"])
    return walk_forward(
        feats[config["features"]["columns"]], **config["walk_forward"], **config["model"]
    )


def backtest_target(config: dict, prices: pd.DataFrame, target: pd.Series) -> pd.DataFrame:
    p = prices.loc[target.index]
    s = config["strategy"]
    return run_backtest(target, p["asset"], p["cash"], s["execution_lag"], s["cost_bps"])


def benchmark_targets(prices: pd.DataFrame, config: dict, index: pd.Index) -> dict[str, pd.Series]:
    """Buy and hold plus two rules that need no hidden states."""
    price = prices["price"]
    vol = build_features(prices, config["features"]["volatility_window"])["volatility"]
    return {
        "Buy and hold": pd.Series(1.0, index=index),
        "200-day average": (price > price.rolling(200).mean()).astype(float).loc[index],
        "Volatility below median": (vol < vol.expanding().median()).astype(float).loc[index],
    }
