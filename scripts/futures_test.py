"""Round 8 of MOMENTUM_PLAN.md: regimes and carry on 68 futures markets, 2000 to March 2024, once.

Usage: python scripts/futures_test.py path/to/pysystemtrade/data/futures
"""

import sys
from pathlib import Path

import pandas as pd
from build_futures import CLASS, load

from regime_detection.backtest import sharpe
from regime_detection.experiment import ROOT, load_config
from regime_detection.futures import (
    UNITS,
    backtest,
    carry_signal,
    combine,
    daily_vol,
    regime_signal,
    scaled_returns,
    simple_trend,
    unit,
)
from regime_detection.stats import bootstrap_sharpe_gap

FIRST, LAST = 2000, 2024
STRICT = 100 - 5 / 7  # seventh single-shot test in this repository
OURS, TREND, STOCKS = "Regimes + carry", "Simple trend rule", "Buy and hold S&P 500"
COSTS = (1.0, 0.0, 0.5, 2.0)  # 1 is the headline: twice the quoted cost of a trade
PERIODS = {"2000-2024": (2000, 2024), "2000-2009": (2000, 2009), "2010-2019": (2010, 2019),
           "2020-2024": (2020, 2024)}  # fmt: skip


def forecasts(data: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    adjusted = data["adjusted"]
    vol = daily_vol(adjusted)
    live = vol.notna()
    signal, fits = regime_signal(scaled_returns(adjusted, vol), FIRST, LAST)
    regimes = unit(signal, UNITS["regime"], live)
    carry = unit(carry_signal(data, vol), UNITS["carry"], live).loc[str(FIRST) :]
    trend = simple_trend(adjusted, live).loc[str(FIRST) :]
    long = live.astype(float).where(live).loc[str(FIRST) :]
    return {
        OURS: combine(regimes, carry),
        TREND: trend,
        "Trend + carry": combine(trend, carry),
        "Regimes alone": regimes,
        "Carry alone": carry,
        "Buy and hold all 68": long,
    }, fits


def buy_and_hold(data: dict[str, pd.DataFrame], cost_multiple: float) -> pd.Series:
    price = data["price"]["SP500"]
    excess = data["adjusted"]["SP500"].diff() / price.shift(1)
    rolls = 2 * data["rolled"]["SP500"] * data["cost"].loc["SP500", "cost"]
    return (excess - rolls * cost_multiple).loc[str(FIRST) :].fillna(0.0)


def drawdown(x: pd.Series) -> float:
    wealth = (1 + x * 0.1 / (x.std() * 252**0.5)).cumprod()  # at 10% volatility a year
    return float((wealth / wealth.cummax() - 1).min())


def main(data: dict[str, pd.DataFrame]) -> None:
    signals, fits = forecasts(data)
    fits.round(5).to_csv(ROOT / "reports/futures_regimes.csv", index_label="fitted_before")
    inf = load_config()["inference"]
    boot = (inf["bootstrap_reps"], inf["mean_block"], inf["seed"])
    rows, traded = [], {}
    for multiple in COSTS:
        net = {STOCKS: buy_and_hold(data, multiple)}
        for name, f in signals.items():
            book = backtest(f, data, CLASS, multiple).loc[str(FIRST) :]
            net[name], traded[name] = book["net"], book["traded"].mean() * 252
        net = pd.DataFrame(net)
        for name in net:
            row = {"cost_multiple": multiple, "strategy": name, "sharpe": sharpe(net[name])}
            if multiple == COSTS[0]:
                row |= {"drawdown_at_10pct_vol": drawdown(net[name]),
                        "traded_per_year": traded.get(name)}  # fmt: skip
                g = bootstrap_sharpe_gap(net[OURS].to_numpy(), net[name].to_numpy(), *boot)
                row |= {"low": g["benchmark_low"], "high": g["benchmark_high"]}
                if name != OURS:
                    s = bootstrap_sharpe_gap(
                        net[OURS].to_numpy(), net[name].to_numpy(), *boot, STRICT
                    )
                    row |= {k: g[k] for k in ("gap", "gap_low", "gap_high")}
                    row |= {"strict_low": s["gap_low"], "strict_high": s["gap_high"]}
            rows.append(row)
        if multiple == COSTS[0]:
            net.round(8).to_csv(ROOT / "reports/futures_daily.csv")
            spans = {n: net[str(a) : str(b)].apply(sharpe) for n, (a, b) in PERIODS.items()}
            spans = pd.DataFrame(spans)
            spans.round(4).to_csv(ROOT / "reports/futures_periods.csv", index_label="strategy")
    table = pd.DataFrame(rows)
    table.round(4).to_csv(ROOT / "reports/futures_test.csv", index=False)
    by_class = {}
    for group in dict.fromkeys(CLASS.values()):
        keep = [c for c in CLASS if CLASS[c] == group]
        part = {k: v if k == "cost" else v[keep] for k, v in data.items()}
        part["cost"] = data["cost"].loc[keep]
        by_class[group] = {
            n: sharpe(backtest(signals[n][keep], part, CLASS)["net"].loc[str(FIRST) :])
            for n in (OURS, TREND)
        }
    by_class = pd.DataFrame(by_class).T
    by_class.round(4).to_csv(ROOT / "reports/futures_classes.csv", index_label="class")
    print(fits.round(3).to_string(), table.round(3).to_string(index=False), sep="\n")
    print(spans.round(2).to_string(), by_class.round(2).to_string(), sep="\n")


if __name__ == "__main__":
    main(load(Path(sys.argv[1])))
