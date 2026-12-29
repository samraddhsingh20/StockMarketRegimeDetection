"""The single test of the first version in ML_PLAN.md: 1 January 2024 to 25 December 2026.

Usage: python scripts/ml_test.py DATA_DIR FORECASTS_DIR     (forecasts are kept for later checks)
"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from ml_build import load
from ml_develop import baselines, describe

from crypto_ml import portfolio as pf
from crypto_ml.features import panel
from crypto_ml.model import Ridge, Trees, labels, walk_forward
from regime_detection.data import TRADING_DAYS
from regime_detection.experiment import ROOT, load_config
from regime_detection.stats import bootstrap_sharpe_gap

START, END = "2024-01-01", "2026-12-25"
STRICT = 100 - 5 / 12  # twelfth single-shot test in this repository
BLOCK = 21
TREES, LINEAR = "Boosted trees", "Linear model"


def kept(folder: Path, name: str, make) -> np.ndarray:
    path = folder / f"{name}.npy"
    if not path.exists():
        np.save(path, make())
    return np.load(path)


if __name__ == "__main__":
    bars, folder = load(Path(sys.argv[1])), Path(sys.argv[2])
    folder.mkdir(parents=True, exist_ok=True)
    p = panel(bars)
    y = labels(p, bars, funding=False)
    forecasts = {
        TREES: kept(folder, "trees", lambda: walk_forward(p, y, START, END, Trees)),
        LINEAR: kept(folder, "linear", lambda: walk_forward(p, y, START, END, Ridge)),
    } | baselines(p)
    main = {
        name: pf.backtest(f, p, bars, START, END, optimise=False) for name, f in forecasts.items()
    }
    runs = {(name, "headline"): b for name, b in main.items()}
    f, cheap = forecasts[TREES], np.where(p.rank <= 10, 6e-4, np.where(p.rank <= 40, 8e-4, 1e-3))
    runs[TREES, "double cost"] = pf.backtest(
        f, p, bars, START, END, optimise=False, cost_multiple=2.0
    )
    runs[TREES, "costs of 6, 8 and 10"] = pf.backtest(
        f, p, bars, START, END, optimise=False, cost=cheap
    )
    runs[TREES, "four hours later"] = pf.backtest(f, p, bars, START, END, optimise=False, lag=1)
    for n in (50, 20):
        fewer = replace(p, tradable=p.tradable & (p.rank <= n))
        runs[TREES, f"{n} most traded coins"] = pf.backtest(
            f, fewer, bars, START, END, optimise=False
        )
    for name in (TREES, LINEAR):
        for year in ("2024", "2025", "2026"):
            runs[name, year] = main[name].loc[year]
    table = pd.DataFrame({"rule": r, "case": c} | describe(b) for (r, c), b in runs.items())
    daily = pd.DataFrame({name: pf.by_day(b).net for name, b in main.items()})
    boot, rows = load_config()["inference"], []
    for other in forecasts:
        if other == TREES:
            continue
        row = {"rule": TREES, "against": other}
        for label, level in (("95", 95.0), ("strict", STRICT)):
            ours, theirs = daily[TREES].to_numpy(), daily[other].to_numpy()
            reps, seed = boot["bootstrap_reps"], boot["seed"]
            g = bootstrap_sharpe_gap(ours, theirs, reps, BLOCK, seed, level)
            for key in ("strategy_low", "strategy_high", "gap_low", "gap_high"):
                row[f"{key}_{label}"] = g[key] * np.sqrt(365 / TRADING_DAYS)
        rows.append(row)
    intervals = pd.DataFrame(rows)
    table.round(3).to_csv(ROOT / "reports/ml_test.csv", index=False)
    intervals.round(3).to_csv(ROOT / "reports/ml_test_intervals.csv", index=False)
    daily.round(8).rename_axis("date").to_csv(ROOT / "reports/ml_test_daily.csv")
    print(table.round(2).to_string(), intervals.round(2).T.to_string(), sep="\n\n")
