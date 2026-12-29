"""After round 8: later trades, higher costs, missing pieces, and what drives the result.

Usage: python scripts/futures_checks.py path/to/pysystemtrade/data/futures
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from build_futures import CLASS, load
from futures_test import FIRST, OURS, STOCKS, TREND, forecasts

from regime_detection.backtest import sharpe
from regime_detection.experiment import ROOT
from regime_detection.futures import backtest


def main() -> None:
    data = load(Path(sys.argv[1]))
    signals, _ = forecasts(data)
    start = str(FIRST)
    daily = pd.read_csv(ROOT / "reports/futures_daily.csv", index_col=0, parse_dates=True)
    rows = {}

    def add(name: str, delay: int = 0, cost: float = 1.0, keep: list[str] | None = None) -> None:
        keep = keep or list(CLASS)
        part = {k: v if k == "cost" else v[keep] for k, v in data.items()}
        part["cost"] = data["cost"].loc[keep]
        rows[name] = {
            n: sharpe(backtest(signals[n][keep].shift(delay), part, CLASS, cost)["net"].loc[start:])
            for n in (OURS, TREND)
        }

    add("as tested")
    for days in (1, 5, 10):
        add(f"traded {days} days later", delay=days)
    for multiple in (3, 4):
        add(f"{2 * multiple} times quoted costs", cost=multiple)
    for group in dict.fromkeys(CLASS.values()):
        add(f"without {group}", keep=[c for c in CLASS if CLASS[c] != group])
    pair = daily[[OURS, TREND]]
    rows["without 2008"] = pair[pair.index.year != 2008].apply(sharpe).to_dict()
    table = pd.DataFrame(rows).T
    table["ratio"] = table[OURS] / table[TREND]
    table.round(4).to_csv(ROOT / "reports/futures_checks.csv", index_label="check")

    ours = daily[OURS] * 0.1 / (daily[OURS].std() * 252**0.5)
    yearly = ours.groupby(ours.index.year).sum()
    full = yearly.loc[: yearly.index[-1] - 1]
    crash = daily[STOCKS].groupby([daily.index.year, daily.index.quarter]).sum()
    quarter = ours.groupby([ours.index.year, ours.index.quarter]).sum()
    worst = crash.nsmallest(10).index
    stocks = daily[STOCKS]
    beta = np.cov(ours, stocks)[0, 1] / stocks.var()
    facts = {
        "return_per_year_at_10pct_vol": ours.mean() * 252,
        "correlation_with_sp500": ours.corr(stocks),
        "correlation_with_trend": daily[OURS].corr(daily[TREND]),
        "beta_to_sp500": beta,
        "full_years": len(full),
        "losing_years": int((full < 0).sum()),
        "worst_year": full.min(),
        "gain_in_10_worst_sp500_quarters": quarter[worst].mean(),
        "winning_quarters_of_those_10": int((quarter[worst] > 0).sum()),
    }
    pd.Series(facts, name="value").round(4).to_csv(
        ROOT / "reports/futures_facts.csv", index_label="fact"
    )
    print(table.round(2).to_string(), pd.Series(facts).round(3).to_string(), sep="\n")


if __name__ == "__main__":
    main()
