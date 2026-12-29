"""Development of the funding-gap strategy on 2023 data only. Not a result.

Usage: python scripts/gaps_develop.py gaps_2023.parquet
"""

import sys

import numpy as np
import pandas as pd

from regime_detection import gaps
from regime_detection.experiment import ROOT

FIELDS = ("binance", "hyper", "binance_funding", "hyper_funding", "volume", "hyper_volume")


def load(path: str) -> tuple[dict[str, pd.DataFrame], pd.Series]:
    table = pd.read_parquet(path)
    table["date"] = pd.to_datetime(table["date"])
    dates = pd.date_range(table["date"].min(), table["date"].max(), name="date")
    data = {k: table.pivot(index="date", columns="coin", values=k).reindex(dates) for k in FIELDS}
    bills = pd.read_csv(ROOT / "data/spy_tbill_daily.csv", index_col=0, parse_dates=True).iloc[:, 1]
    return data, bills.reindex(dates, method="ffill").shift(1).bfill() / 36500


def sharpe(net: pd.Series, days: int = 1) -> float:
    """Yearly Sharpe from profits summed over blocks of `days`. Long blocks count slow swings."""
    x = net.to_numpy()[len(net) % days :].reshape(-1, days).sum(1)
    return float(x.mean() / x.std() * np.sqrt(gaps.DAYS / days)) if x.std() > 0 else 0.0


def describe(b: pd.DataFrame) -> dict[str, float]:
    total = b.net.cumsum()
    year = 100 * gaps.DAYS / len(b)
    return {"sharpe": sharpe(b.net), "sharpe_28_day": sharpe(b.net, 28),
            "return_pct": b.net.sum() * year, "volatility_pct": b.net.std() * 100 * gaps.DAYS**0.5,
            "worst_fall_pct": (total - total.cummax()).min() * 100, "coins": b.coins.mean(),
            "size": b["size"].mean(), "trades_a_year": b.traded.sum() * year / 100,
            "funding_pct": b.funding.sum() * year, "hedge_pct": b.hedge.sum() * year,
            "cash_pct": -b.cash.sum() * year, "cost_pct": -b.cost.sum() * year}  # fmt: skip


if __name__ == "__main__":
    data, cash = load(sys.argv[1])
    s = gaps.strategy(data, cash, pd.date_range("2023-06-30", data["binance"].index[-1], freq="ME"))
    rows = []
    for rule, side in s["side"].items():
        for m in (1, 2):
            b = gaps.backtest(side, data, s["p"], cash, m)["2023-07-15":]
            rows.append({"rule": rule, "cost": m} | describe(b))
    table = pd.DataFrame(rows).round(2)
    table.to_csv(ROOT / "reports/gaps_development.csv", index=False)
    print(table.to_string())
