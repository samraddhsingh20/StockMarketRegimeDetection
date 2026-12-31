"""Fit the hourly model on everything up to now, for the forward test on live prices.

Usage: python scripts/ml_hourly_freeze.py DATA_DIR
"""

import sys
from pathlib import Path

import pandas as pd
from ml_build import load

from crypto_ml.hourly import HORIZONS, collect, fit
from crypto_ml.model import labels
from regime_detection.experiment import ROOT

if __name__ == "__main__":
    out = ROOT / "models/hourly"
    out.mkdir(parents=True, exist_ok=True)
    bars = load(Path(sys.argv[1]))
    p = collect(bars)
    # Rows without a label yet drop out by themselves.
    model = fit(p, {h: labels(p, bars, h) for h in HORIZONS}, p.times[-1] + pd.Timedelta(days=2))
    model.save(out, "trees")
    print("trained to", p.times[-1], "weights", [round(w, 3) for w in model.weights])
