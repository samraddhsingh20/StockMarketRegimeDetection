"""Development for round 9 of MOMENTUM_PLAN.md. Reads 2020-2023 only.

Usage: python scripts/funding_develop.py path/to/dev_panel.parquet
"""

import sys

import numpy as np
import pandas as pd

from regime_detection import funding as f
from regime_detection.experiment import ROOT

OURS = "Regimes + coin funding"
START, END = "2021-03-01", "2023-12-31"


def load(path: str, last: str) -> tuple[dict[str, pd.DataFrame], pd.Series]:
    long = pd.read_parquet(path) if str(path).endswith("parquet") else pd.read_csv(path)
    long["date"] = pd.to_datetime(long["date"])
    long = long[long["date"] <= last]
    names = ["spot", "perp", "funding", "spot_volume", "perp_volume"]
    data = {n: long.pivot(index="date", columns="symbol", values=n) for n in names}
    bills = pd.read_csv(ROOT / "data/spy_tbill_daily.csv", index_col=0, parse_dates=True)
    rate = bills["tbill_3m_pct"].reindex(data["spot"].index, method="ffill").shift(1)
    return data, rate / 100 / f.DAYS


def simple_rules(data, cash) -> dict[str, pd.DataFrame]:
    """The same trade with no HMM."""
    held, need = f.universe(data), f.CAPITAL * cash
    out = {"Always on": f.targets(held)}
    for days in (3, 7, 14):
        average = data["funding"].rolling(days, min_periods=days).mean()
        for payback in (20, 40):  # enter if this many days of the extra income repay both trades
            on = f.hold_while(average, need + 2 * f.COST / payback, need, held)
            out[f"Coin funding, {days}d average, {payback}d payback"] = f.targets(on)
    market = f.market_funding(data["funding"], held, cash).rolling(7).mean().to_numpy()[:, None]
    week = data["funding"].rolling(7, min_periods=7).mean().gt(need, axis=0)
    for level in (0.0, 0.5, 1.0):
        out[f"Market funding, 7d average > {level}"] = f.targets(held & week & (market > level))
    return out


def annual_sharpe(x: pd.Series) -> float:
    return x.mean() / x.std() * np.sqrt(f.DAYS) if x.std() > 0 else np.nan


def describe(net: pd.Series) -> dict[str, float]:
    total = net.cumsum()
    row = {"sharpe": annual_sharpe(net), "return_pct": net.mean() * f.DAYS * 100,
           "volatility_pct": net.std() * np.sqrt(f.DAYS) * 100,
           "worst_fall_pct": (total - total.cummax()).min() * 100}  # fmt: skip
    return row | {f"sharpe_{y}": annual_sharpe(v) for y, v in net.groupby(net.index.year)}


if __name__ == "__main__":
    data, cash = load(sys.argv[1], END)
    rules = simple_rules(data, cash)
    result = f.spell_strategy(data, cash)
    rules = {OURS: result["target"]} | rules
    rows = {n: describe(f.backtest(t, data, cash).net.loc[START:]) for n, t in rules.items()}
    for name in (OURS, "Coin funding, 14d average, 20d payback",
                 "Market funding, 7d average > 0.5"):  # fmt: skip
        for label, k in (("double cost", {"cost": 2 * f.COST}), ("one day later", {"lag": 2})):
            rows[f"{name}, {label}"] = describe(
                f.backtest(rules[name], data, cash, **k).net.loc[START:]
            )
    print(pd.DataFrame(rows).T.round(2).to_string())
    last = list(result["models"].values())[-1]
    on = result["market_on"].loc[START:]
    print(last, on.groupby(on.index.year).mean().round(3).to_dict())
