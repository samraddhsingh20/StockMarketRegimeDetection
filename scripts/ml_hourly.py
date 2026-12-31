"""The third version: hourly decisions, two horizons, small trees, traded by the fast C++ engine.

Usage: python scripts/ml_hourly.py DATA_DIR MODELS_DIR FIRST LAST REPORT_NAME

Development runs it on 2021-07-01 to 2023-12-31, and every setting was chosen there. From 2024-01-01
it is a third look at years that the earlier versions have already shown us, not a clean test.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from ml_build import load
from ml_develop import describe
from ml_test import BLOCK

from crypto_ml import portfolio as pf
from crypto_ml.hourly import backtest, collect, walk_forward
from crypto_ml.native import QuickEngine
from regime_detection.data import TRADING_DAYS
from regime_detection.experiment import ROOT, load_config
from regime_detection.stats import bootstrap_sharpe_gap

if __name__ == "__main__":
    folder, (first, last, name) = Path(sys.argv[2]), sys.argv[3:6]
    stop = pd.Timestamp(last) + pd.Timedelta(days=1)
    bars = load(Path(sys.argv[1])).between(None, stop + pd.Timedelta(hours=1))
    p = collect(bars)
    print(p.x.shape, "inputs", flush=True)
    forecast, files, weights = walk_forward(p, bars, first, last, folder)
    np.save(folder / f"forecast_{first}.npy", forecast)

    engine, began = QuickEngine(bars.close.columns), time.perf_counter()
    traded = engine.replay(bars, files, first, stop, False, weights)
    seconds = time.perf_counter() - began
    traded = traded.loc[traded.index < stop]
    cost = pf.costs(p)
    cheap = np.where(p.rank <= 10, 6e-4, np.where(p.rank <= 40, 8e-4, 1e-3))

    def run(**k):
        return backtest(forecast, p, bars, first, stop, **k)

    runs = {"headline: C++ engine": traded, "the same in Python": run()}
    gap = (runs["the same in Python"].net - traded.net).resample("D").sum().abs().max()
    runs |= {"double cost": run(cost=2 * cost), "costs of 6, 8 and 10": run(cost=cheap),
             "one hour later": run(lag=1), "four hours later": run(lag=4)}  # fmt: skip
    runs |= {str(y): traded.loc[str(y)] for y in sorted(set(traded.index.year))}
    table = pd.DataFrame({"case": k} | describe(b) for k, b in runs.items())
    daily = pf.by_day(traded).net
    boot = load_config()["inference"]
    ours = daily.to_numpy()
    g = bootstrap_sharpe_gap(ours, ours, boot["bootstrap_reps"], BLOCK, boot["seed"])
    year = np.sqrt(365 / TRADING_DAYS)
    facts = {"sharpe_low": float(g["strategy_low"] * year),
             "sharpe_high": float(g["strategy_high"] * year),
             "worst_daily_gap_to_python": float(gap),
             "coins": len(bars.close.columns), "hours": len(traded),
             "replay_seconds": round(seconds, 1)}  # fmt: skip
    table.round(3).to_csv(ROOT / f"reports/{name}.csv", index=False)
    daily.round(8).rename_axis("date").to_csv(ROOT / f"reports/{name}_daily.csv")
    (ROOT / f"reports/{name}.json").write_text(json.dumps(facts, indent=1) + "\n")
    print(table.round(2).to_string(), json.dumps(facts, indent=1), sep="\n")
