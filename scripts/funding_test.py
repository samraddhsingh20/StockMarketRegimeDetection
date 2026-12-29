"""Round 9 of MOMENTUM_PLAN.md: hedged funding income, January 2024 to September 2026, once.

Usage: python scripts/funding_test.py path/to/panel.parquet
"""

import sys

import numpy as np
import pandas as pd
from funding_develop import OURS, annual_sharpe, describe, load

from regime_detection import funding as f
from regime_detection.data import TRADING_DAYS
from regime_detection.experiment import ROOT, load_config
from regime_detection.stats import bootstrap_sharpe_gap

START, END = "2024-01-01", "2026-09-30"
STRICT = 100 - 5 / 8  # eighth single-shot test in this repository
BLOCK = 60  # days in a bootstrap block: funding spells last weeks
TO_YEAR = np.sqrt(f.DAYS / TRADING_DAYS)  # the bootstrap annualises for 252 days
ALWAYS, COIN = "Always on", "Coin funding, no HMM"
CASES = {"": {}, "double cost": {"cost": 2 * f.COST}, "one day later": {"lag": 2}}


def compare(ours: pd.Series, other: pd.Series, reps: int, seed: int) -> dict[str, float]:
    row = {"gap": annual_sharpe(ours) - annual_sharpe(other)}
    for name, level in (("95", 95.0), ("strict", STRICT)):
        g = bootstrap_sharpe_gap(ours.to_numpy(), other.to_numpy(), reps, BLOCK, seed, level)
        for key in ("strategy_low", "strategy_high", "gap_low", "gap_high"):
            row[f"{key}_{name}"] = g[key] * TO_YEAR
    return row


if __name__ == "__main__":
    data, cash = load(sys.argv[1], END)
    result = f.spell_strategy(data, cash)
    held = result["held"]
    rules = {
        OURS: result["target"],
        ALWAYS: f.targets(held),
        COIN: f.targets(f.coin_rule(data, cash, held)),
        "Market switch, no coin rule": f.targets(held.mul(result["market_on"], axis=0)),
    }
    runs = {
        (rule, case): f.backtest(target, data, cash, **k).loc[START:]
        for rule, target in rules.items()
        for case, k in CASES.items()
    }
    rows = []
    for (rule, case), b in runs.items():
        extra = {"days_invested_pct": (b["size"] > 0).mean() * 100, "coins": b.coins.mean(),
                 "funding_pct": b.funding.sum() * 100, "hedge_pct": b.hedge.sum() * 100,
                 "cash_pct": b.cash.sum() * 100, "cost_pct": b.cost.sum() * 100,
                 "stuck_pct": b.stuck.sum() * 100}  # fmt: skip
        rows.append({"rule": rule, "case": case or "headline"} | describe(b.net) | extra)
    bitcoin = data["spot"]["BTCUSDT"].pct_change(fill_method=None).fillna(0) - cash
    rows.append({"rule": "Buy and hold bitcoin", "case": "headline"} | describe(bitcoin[START:]))
    table = pd.DataFrame(rows).round(3)

    boot = load_config()["inference"]
    net = {rule: runs[rule, ""].net for rule in rules} | {"Bitcoin": bitcoin[START:]}
    gaps = pd.DataFrame(
        {"against": other} | compare(net[OURS], net[other], boot["bootstrap_reps"], boot["seed"])
        for other in net
        if other != OURS
    ).round(3)
    table.to_csv(ROOT / "reports/funding_test.csv", index=False)
    gaps.to_csv(ROOT / "reports/funding_test_gaps.csv", index=False)
    daily = pd.DataFrame(net)
    daily["market_on"] = result["market_on"].astype(int)
    daily.round(8).rename_axis("date").to_csv(ROOT / "reports/funding_test_daily.csv")
    print(table.to_string(), gaps.T.to_string(), sep="\n\n")
