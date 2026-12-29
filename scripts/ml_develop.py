"""Development of the machine learning strategy on data to the end of 2023. Not a result.

Usage: python scripts/ml_develop.py DATA_DIR
"""

import sys
from pathlib import Path

import pandas as pd
from ml_build import load

from crypto_ml import portfolio as pf
from crypto_ml.features import Panel, panel
from crypto_ml.model import Ridge, labels, walk_forward
from regime_detection.experiment import ROOT

START, END = "2021-07-01", "2023-12-31"


def describe(b: pd.DataFrame) -> dict[str, float]:
    d = pf.by_day(b)
    total, year = d.net.cumsum(), 100 * 365 / len(d)
    return {"sharpe": pf.sharpe(d.net), "sharpe_28_day": pf.sharpe(d.net, 28),
            "sharpe_before_costs": pf.sharpe(d.net + d.cost), "return_pct": d.net.sum() * year,
            "volatility_pct": d.net.std() * 100 * 365**0.5,
            "worst_fall_pct": (total - total.cummax()).min() * 100,
            "cost_pct": d.cost.sum() * year, "funding_pct": d.funding.sum() * year,
            "traded_a_day": d.traded.mean(), "gross": d.gross.mean(), "coins": d.coins.mean(),
            "positive_months_pct": (d.net.resample("ME").sum() > 0).mean() * 100}  # fmt: skip


def baselines(p: Panel) -> dict:
    """Simple rules on the same coins, costs and trading."""
    return {"Yesterday's losers": -p.x["return_24h_rank"].to_numpy(),
            "Last week's winners": p.x["return_168h_rank"].to_numpy(),
            "Near the top of the week's range": p.x["range_168h_rank"].to_numpy(),
            "Low funding": -p.x["funding_7d_rank"].to_numpy()}  # fmt: skip


if __name__ == "__main__":
    bars = load(Path(sys.argv[1])).between(None, "2024-01-01 00:00")
    p = panel(bars)
    y = labels(p, bars)
    forecasts = {"Boosted trees": walk_forward(p, y, START, END),
                 "Linear model": walk_forward(p, y, START, END, Ridge)} | baselines(p)  # fmt: skip
    rows = []
    for name, f in forecasts.items():
        b = pf.backtest(f, p, bars, START, END)
        years = {y: pf.sharpe(d.net) for y, d in pf.by_day(b).groupby(pf.by_day(b).index.year)}
        rows.append({"rule": name} | describe(b) | years)
    table = pd.DataFrame(rows).round(2)
    table.to_csv(ROOT / "reports/ml_development.csv", index=False)
    print(table.T.to_string())
