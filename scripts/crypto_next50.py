"""Round 11 of MOMENTUM_PLAN.md: the version without an HMM on coins ranked 31 to 80, once.

Usage: python scripts/crypto_next50.py path/to/crypto.parquet
"""

import sys

import numpy as np
import pandas as pd
from crypto_develop import describe, load
from crypto_test import END, START, TO_YEAR

from regime_detection.crypto.simulate import simulate
from regime_detection.crypto.strategy import simple_weights
from regime_detection.experiment import ROOT, load_config
from regime_detection.stats import bootstrap_sharpe_gap

NEXT, TOP = "Next 50 coins", "Top 30 coins (already seen)"
STRICT = 100 - 5 / 10  # tenth single-shot test in this repository

if __name__ == "__main__":
    market = load(sys.argv[1], END)
    after = simple_weights(market, size=50, skip=30)
    rules = {
        NEXT: after,
        f"{NEXT}, relative strength only": simple_weights(market, 50, 30, {"relative": 1.0}),
        TOP: simple_weights(market),
    }
    runs = {name: simulate(w, market).loc[START:] for name, w in rules.items()}
    for multiple in (0, 4 / 3, 2):
        name = f"{NEXT}, {15 * multiple:.0f} bps a trade"
        runs[name] = simulate(after, market, cost_multiple=multiple).loc[START:]
    table = pd.DataFrame({name: describe(run) for name, run in runs.items()}).T.round(3)
    inf = load_config()["inference"]
    boot = (inf["bootstrap_reps"], inf["mean_block"], inf["seed"])
    for name in table.index:
        x = runs[name].profit.to_numpy()
        for label, level in (("95", 95.0), ("strict", STRICT)):
            g = bootstrap_sharpe_gap(x, np.zeros(len(x)), *boot, level)
            table.loc[name, f"low_{label}"] = round(g["strategy_low"] * TO_YEAR, 3)
            table.loc[name, f"high_{label}"] = round(g["strategy_high"] * TO_YEAR, 3)
    table.to_csv(ROOT / "reports/crypto_next50.csv", index_label="strategy")
    daily = pd.DataFrame({name: runs[name].profit for name in rules}).round(8)
    daily.to_csv(ROOT / "reports/crypto_next50_daily.csv")
    print(table.T.to_string(), daily.corr().round(2).to_string(), sep="\n\n")
