"""Checks made after the round 9 test. They change nothing in the rule.

Usage: python scripts/funding_checks.py path/to/panel.parquet
"""

import sys

import pandas as pd
from funding_develop import OURS, annual_sharpe, load
from funding_test import COIN, END, START

from regime_detection import funding as f
from regime_detection.experiment import ROOT


def best(net: pd.Series, days: int) -> tuple[int, int]:
    end = int(net.rolling(days).sum().to_numpy()[days - 1 :].argmax()) + days
    return end - days, end


if __name__ == "__main__":
    data, cash = load(sys.argv[1], END)
    result = f.spell_strategy(data, cash)
    rules = {OURS: result["target"], COIN: f.targets(f.coin_rule(data, cash, result["held"]))}
    rows = []
    for name, target in rules.items():
        for bps in (10, 15, 20, 25, 30, 40):
            net = f.backtest(target, data, cash, cost=bps / 1e4).net.loc[START:]
            rows.append((name, f"{bps} bps a trade", annual_sharpe(net), net.sum() * 100))
        net = f.backtest(target, data, cash).net.loc[START:]
        rows.append((name, "without its best 60 days in a row",
                     annual_sharpe(net.drop(net.index[slice(*best(net, 60))])),
                     net.sum() * 100 - net.rolling(60).sum().max() * 100))  # fmt: skip
    out = pd.DataFrame(rows, columns=["rule", "check", "sharpe", "total_profit_pct"]).round(3)
    out.to_csv(ROOT / "reports/funding_checks.csv", index=False)
    print(out.to_string())
