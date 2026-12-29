"""Round 10 of MOMENTUM_PLAN.md: the crypto portfolio, January 2024 to 26 December 2026, once.

Usage: python scripts/crypto_test.py path/to/crypto.parquet
"""

import sys

import numpy as np
import pandas as pd
from crypto_develop import BITCOIN, CASES, COINS, FIXED, NO_HMM, OURS, describe, load, portfolios

from regime_detection.crypto.simulate import simulate
from regime_detection.crypto.strategy import DAYS, fit_models
from regime_detection.data import TRADING_DAYS
from regime_detection.experiment import ROOT, load_config
from regime_detection.stats import bootstrap_sharpe_gap

START, END = "2024-01-01", "2026-12-26"
STRICT = 100 - 5 / 9  # ninth single-shot test in this repository
TO_YEAR = np.sqrt(DAYS / TRADING_DAYS)  # the bootstrap annualises for 252 days


def intervals(net: dict[str, pd.Series]) -> pd.DataFrame:
    inf = load_config()["inference"]
    boot = (inf["bootstrap_reps"], inf["mean_block"], inf["seed"])
    rows = []
    for other in (COINS, BITCOIN, FIXED, NO_HMM):
        row = {"against": other}
        for name, level in (("95", 95.0), ("strict", STRICT)):
            g = bootstrap_sharpe_gap(net[OURS].to_numpy(), net[other].to_numpy(), *boot, level)
            for key in ("strategy_low", "strategy_high", "gap", "gap_low", "gap_high"):
                row[f"{key}_{name}"] = g[key] * TO_YEAR
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    market = load(sys.argv[1], END)
    models = fit_models(market, pd.Timestamp(END).year)
    rules = portfolios(market, models)
    runs = {name: simulate(w, market).loc[START:] for name, w in rules.items()}
    for label, k in CASES.items():
        runs[f"{OURS}, {label}"] = simulate(rules[OURS], market, **k).loc[START:]
    table = pd.DataFrame({name: describe(run) for name, run in runs.items()}).T.round(3)
    gaps = intervals({name: runs[name].profit for name in rules}).round(3)
    models.save(ROOT / "reports/crypto_models.json")
    table.to_csv(ROOT / "reports/crypto_test.csv", index_label="strategy")
    gaps.to_csv(ROOT / "reports/crypto_test_gaps.csv", index=False)
    pd.DataFrame({name: runs[name].profit for name in rules}).round(8).to_csv(
        ROOT / "reports/crypto_test_daily.csv"
    )
    print(table.to_string(), gaps.T.to_string(), sep="\n\n")
