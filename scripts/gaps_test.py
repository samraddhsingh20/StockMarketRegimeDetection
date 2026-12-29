"""The single test of round 12 in MOMENTUM_PLAN.md: 1 January 2024 to 30 July 2026.

Usage: python scripts/gaps_test.py gaps_all.parquet
"""

import sys

import numpy as np
import pandas as pd
from gaps_develop import describe, load

from regime_detection import gaps
from regime_detection.data import TRADING_DAYS
from regime_detection.experiment import ROOT, load_config
from regime_detection.stats import bootstrap_sharpe_gap

START, END, TRADED = "2024-01-01", "2026-07-30", "2025-06-01"
STRICT = 100 - 5 / 11  # eleventh single-shot test in this repository
BLOCK = 60
OURS, PLAIN = "HMM and average", "Average, no HMM"
CASES = {"headline": {}, "double cost": {"cost_multiple": 2.0}, "one day later": {"lag": 2}}

if __name__ == "__main__":
    data, cash = load(sys.argv[1])
    refits = pd.date_range("2023-12-31", END, freq="3ME")
    s = gaps.strategy(data, cash, refits)
    runs = {(rule, case): gaps.backtest(side, data, s["p"], cash, **k)[START:END]
            for rule, side in s["side"].items() for case, k in CASES.items()}  # fmt: skip
    liquid = data["hyper_volume"].rolling(30, min_periods=20).median() > 1e6
    for rule in s["side"]:
        q = dict(s["p"], tradable=s["p"]["tradable"] & liquid)
        deep = gaps.directions(s["forecasts"][rule], q, cash)
        runs[rule, "over $1m a day on Hyperliquid"] = gaps.backtest(deep, data, q, cash)[
            "2025-07-01":END
        ]
        for year in ("2024", "2025", "2026"):
            runs[rule, year] = runs[rule, "headline"].loc[year]
        runs[rule, "traded prices only"] = runs[rule, "headline"][TRADED:]
    table = pd.DataFrame({"rule": r, "case": c} | describe(b) for (r, c), b in runs.items())
    boot, rows = load_config()["inference"], []
    ours = runs[OURS, "headline"].net
    for other in (PLAIN, "HMM alone"):
        row = {"rule": OURS, "against": other}
        for name, level in (("95", 95.0), ("strict", STRICT)):
            net = runs[other, "headline"].net.to_numpy()
            reps, seed = boot["bootstrap_reps"], boot["seed"]
            b = bootstrap_sharpe_gap(ours.to_numpy(), net, reps, BLOCK, seed, level)
            for key in ("strategy_low", "strategy_high", "gap_low", "gap_high"):
                row[f"{key}_{name}"] = b[key] * np.sqrt(gaps.DAYS / TRADING_DAYS)
        rows.append(row)
    intervals = pd.DataFrame(rows)
    table.round(3).to_csv(ROOT / "reports/gaps_test.csv", index=False)
    intervals.round(3).to_csv(ROOT / "reports/gaps_test_intervals.csv", index=False)
    daily = pd.DataFrame({r: runs[r, "headline"].net for r in s["side"]})
    daily.round(8).rename_axis("date").to_csv(ROOT / "reports/gaps_test_daily.csv")
    print(table.round(2).to_string(), intervals.round(2).T.to_string(), sep="\n\n")
