"""Round 7 of MOMENTUM_PLAN.md: the same version on commodity futures, all costs included, once.

Usage: python scripts/momentum_commodity_test.py path/to/pysystemtrade/data/futures
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from build_commodities import equal_risk, panel
from momentum_simple_rules import published

from regime_detection.backtest import sharpe
from regime_detection.experiment import ROOT, load_config
from regime_detection.momentum import (
    CHOSEN,
    LAG,
    average,
    controls,
    cross_weights,
    kelly_exposure,
    load_regions,
    momentum_features,
    regime_forecasts,
    simulate,
    smooth,
)
from regime_detection.stats import bootstrap_sharpe_gap

FIRST, LAST = 1975, 2024
SPREAD_DAYS = 21  # each day's trade is a 21st of the change, so turnover is low
COSTS = (0.0005, 0.0, 0.001, 0.002)  # per unit traded, each way. The first is the headline
STRICT = 100 - 5 / 6  # sixth single-shot test in this repository
HMM, HOLD = "HMM", "Unmanaged momentum"


def factor(futures: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The gross factor the model reads, its contract weights, contract returns and rolls."""
    returns, rolled = panel(futures)
    scale = equal_risk(returns)
    scaled = returns * scale.shift(1)
    sides = cross_weights(scaled)
    ready = sides.notna().any(axis=1).shift(1, fill_value=False)
    gross = (sides.shift(1) * scaled.fillna(0)).sum(axis=1)
    data = pd.DataFrame({"momentum": gross, "market": scaled.mean(axis=1)})[ready].dropna()
    weights = (sides * scale).fillna(0.0).rolling(SPREAD_DAYS, min_periods=1).mean()
    return data, weights, returns.fillna(0.0), rolled


def exposure(job: tuple) -> pd.Series:
    data, spec = job
    us = momentum_features(load_regions(ROOT / "data")["us"])
    return kelly_exposure(regime_forecasts(us, momentum_features(data), spec, FIRST, LAST))


def book(position: pd.Series, weights, returns, rolled) -> pd.DataFrame:
    """Gross return and value traded, counting drift, daily rebalancing and two trades per roll."""
    days = position.index
    w = weights.shift(LAG).loc[days].to_numpy() * position.to_numpy()[:, None]
    r = returns.loc[days].to_numpy()
    before = np.vstack([np.zeros(w.shape[1]), w[:-1] * (1 + r[:-1])])
    traded = np.abs(w - before) + 2 * np.abs(before) * rolled.loc[days].to_numpy()
    return pd.DataFrame({"gross": (w * r).sum(axis=1), "traded": traded.sum(axis=1)}, index=days)


def main() -> None:
    data, weights, returns, rolled = factor(Path(sys.argv[1]))
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as workers:
        parts = list(workers.map(exposure, [(data, s) for s in CHOSEN]))
    rules = controls(momentum_features(data)) | published(data)
    targets = pd.DataFrame({HMM: smooth(average(parts))})
    for name, rule in rules.items():
        targets[name] = smooth(rule.dropna())
    targets = targets.dropna()
    books = {n: simulate(targets[n], data["momentum"])["position"] for n in targets}
    books[HOLD] = pd.Series(1.0, targets.index).where(np.arange(len(targets)) >= LAG, 0.0)
    books = {n: book(p, weights, returns, rolled) for n, p in books.items()}

    inf = load_config()["inference"]
    boot = (inf["bootstrap_reps"], inf["mean_block"], inf["seed"])
    rows = []
    for cost in COSTS:
        net = pd.DataFrame({n: b["gross"] - b["traded"] * cost for n, b in books.items()})
        if cost == COSTS[0]:
            net.round(8).to_csv(ROOT / "reports/momentum_daily_commodity.csv")
        for name in net:
            row = {"cost_bps": cost * 1e4, "strategy": name, "sharpe": sharpe(net[name])}
            row["ratio"] = row["sharpe"] / sharpe(net[HOLD])
            row["traded_per_year"] = books[name]["traded"].mean() * 252
            if name == HOLD or (name != HMM and cost == COSTS[0]):
                pair = net[HMM].to_numpy(float), net[name].to_numpy(float)
                levels = (("", 95.0), ("_strict", STRICT)) if cost == COSTS[0] else (("", 95.0),)
                for tag, level in levels:
                    g = bootstrap_sharpe_gap(*pair, *boot, level)
                    row |= {f"hmm_minus{tag}_{k}": g[k] for k in ("gap", "gap_low", "gap_high")}
            rows.append(row)
    table = pd.DataFrame(rows)
    table.round(4).to_csv(ROOT / "reports/momentum_commodity_test.csv", index=False)
    print(targets.index[0].date(), targets.index[-1].date(), len(targets))
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
