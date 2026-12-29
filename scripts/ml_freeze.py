"""Fit the live model on everything up to now and save what the live program needs.

Usage: python scripts/ml_freeze.py DATA_DIR
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from ml_build import load

from crypto_ml.features import panel
from crypto_ml.model import Trees, labels
from regime_detection.experiment import ROOT

if __name__ == "__main__":
    out = ROOT / "models"
    out.mkdir(exist_ok=True)
    bars = load(Path(sys.argv[1]))
    first_hour = bars.close.apply(pd.Series.first_valid_index)
    p = panel(bars)
    y = labels(p, bars)
    known = np.isfinite(y)
    model = Trees().fit(p.x[known], y[known])
    for seed, booster in zip(model.seeds, model.boosters, strict=True):
        booster.save_model(out / f"trees_{seed}.txt")
    # The live exchange is smaller than Binance, so there a coin is given Binance's usual volume for
    # its rank. Listing dates stand in for the coin's age.
    recent = p.time >= p.time[-1] - 6 * 90
    rank = pd.Series(p.rank[p.time[recent], p.coin[recent]].astype(int))
    size = pd.Series(p.x["size"][recent].to_numpy()).groupby(rank).median()
    listed = {c: str(t) for c, t in first_hour.items() if pd.notna(t)}
    text = {"trained_to": str(p.times[p.time[known]].max()), "columns": list(p.x.columns),
            "size_by_rank": {int(k): round(float(v), 4) for k, v in size.items()},
            "listed": listed}  # fmt: skip
    (out / "live.json").write_text(json.dumps(text, indent=1))
    # Forecasts on the last days of the research data, to compare the live feed with.
    last = p.time >= p.time[-1] - 11
    check = pd.DataFrame({"time": p.times[p.time[last]], "coin": p.coins[p.coin[last]],
                          "forecast": model.predict(p.x[last])})  # fmt: skip
    check.round(6).to_csv(out / "research_forecasts.csv", index=False)
    print(int(known.sum()), "rows, trained to", text["trained_to"])
