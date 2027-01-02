"""The second version of the strategy: funding in the label, and an optimiser that weighs costs.

Usage: python scripts/ml_second.py DATA_DIR FORECASTS_DIR FIRST LAST REPORT_NAME

Development runs it on 2021-07-01 to 2023-12-31. From 2024-01-01 it is a second look at data that
the first version's test has already shown us, so its result there is not a clean test.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from ml_build import load
from ml_develop import baselines, describe
from ml_test import BLOCK, kept

from crypto_ml import portfolio as pf
from crypto_ml.features import panel
from crypto_ml.model import Ridge, Trees, labels, walk_forward
from regime_detection.data import TRADING_DAYS
from regime_detection.experiment import ROOT, load_config
from regime_detection.stats import bootstrap_sharpe_gap

TREES, LINEAR = "Boosted trees", "Linear model"

if __name__ == "__main__":
    folder, (first, last, name) = Path(sys.argv[2]), sys.argv[3:6]
    folder.mkdir(parents=True, exist_ok=True)
    bars = load(Path(sys.argv[1]))
    p = panel(bars)
    y = labels(p, bars)
    trees = kept(folder, f"trees_{first}", lambda: walk_forward(p, y, first, last, Trees))
    linear = kept(folder, f"linear_{first}", lambda: walk_forward(p, y, first, last, Ridge))
    cost = pf.costs(p)
    cheap = np.where(p.rank <= 10, 6e-4, np.where(p.rank <= 40, 8e-4, 1e-3))

    def run(forecast, **k):
        return pf.backtest(forecast, p, bars, first, last, **k)

    runs = {
        (TREES, "headline"): run(trees),
        (LINEAR, "headline"): run(linear),
        (TREES, "without the optimiser"): run(trees, optimise=False),
        (TREES, "double cost"): run(trees, cost=2 * cost),
        (TREES, "costs of 6, 8 and 10"): run(trees, cost=cheap),
        (TREES, "four hours later"): run(trees, lag=1),
    }
    for rule, f in baselines(p).items():
        runs[rule, "without the optimiser"] = run(f, optimise=False)
    years = sorted(set(runs[TREES, "headline"].index.year))
    for rule in (TREES, LINEAR):
        for year in years:
            runs[rule, str(year)] = runs[rule, "headline"].loc[str(year)]
    table = pd.DataFrame({"rule": r, "case": c} | describe(b) for (r, c), b in runs.items())
    daily = pd.DataFrame(
        {r: pf.by_day(b).net for (r, c), b in runs.items() if c in ("headline",)}
        | {f"{TREES}, no optimiser": pf.by_day(runs[TREES, "without the optimiser"]).net}
    )
    boot, rows = load_config()["inference"], []
    for other in daily.columns[1:]:
        ours, theirs = daily[TREES].to_numpy(), daily[other].to_numpy()
        g = bootstrap_sharpe_gap(ours, theirs, boot["bootstrap_reps"], BLOCK, boot["seed"])
        keys = ("strategy_low", "strategy_high", "gap_low", "gap_high")
        rows.append(
            {"rule": TREES, "against": other}
            | {k: g[k] * np.sqrt(365 / TRADING_DAYS) for k in keys}
        )
    intervals = pd.DataFrame(rows)
    table.round(3).to_csv(ROOT / f"reports/{name}.csv", index=False)
    intervals.round(3).to_csv(ROOT / f"reports/{name}_intervals.csv", index=False)
    daily.round(8).rename_axis("date").to_csv(ROOT / f"reports/{name}_daily.csv")
    print(table.round(2).to_string(), intervals.round(2).to_string(), sep="\n\n")
