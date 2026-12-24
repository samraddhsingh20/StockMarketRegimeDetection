"""Stage 2 of RESEARCH_PLAN.md: run the chosen version on 2013-2026."""

import json
from dataclasses import replace

import pandas as pd

from regime_detection.allocation import (
    Spec,
    load_assets,
    make_forecast,
    simulate,
    static_mix,
    target_weights,
)
from regime_detection.backtest import max_drawdown, sharpe
from regime_detection.experiment import ROOT, load_config
from regime_detection.stats import bootstrap_sharpe_gap, deflated_sharpe

REPORTS = ROOT / "reports"
PERIODS = {
    "Development (1998-2012)": ("1998", "2012"),
    "Final test (2013 on)": ("2013", None),
    "Combined (1998 on)": ("1998", None),
}
NAME = "Regime allocation"


def main() -> None:
    data = load_assets(ROOT / "data/multi_asset_daily.csv")
    winner = Spec(**json.loads((REPORTS / "research_winner.json").read_text()))
    control = replace(winner, observations="none", n_states=0, stress_cut=False, blend=False)
    target = target_weights(data, winner, make_forecast(data, winner))
    index = target.index
    books = {
        NAME: simulate(target, data),
        "SPY buy and hold": static_mix(data, [1.0], index),
        "Equal-weight mix": static_mix(data, [1 / 3] * 3, index),
        "Same engine, no HMM": simulate(
            target_weights(data, control, make_forecast(data, control)), data
        ),
        "Check: lag 2 days": simulate(target, data, lag=2),
        "Check: costs 10 bps": simulate(target, data, cost=1e-3),
    }
    inf = load_config()["inference"]
    rows, gaps = {}, {}
    for period, (a, b) in PERIODS.items():
        ours = books[NAME].loc[a:b]
        for name, book in books.items():
            x = book.loc[a:b]
            years = len(x) / 252
            rows[period, name] = {
                "sharpe": sharpe(x["excess"]),
                "sharpe_lift_of_strategy": sharpe(ours["excess"]) / sharpe(x["excess"]),
                "cagr": (1 + x["net"]).prod() ** (1 / years) - 1,
                "volatility": x["net"].std() * 252**0.5,
                "max_drawdown": max_drawdown(x["net"]),
                "turnover_per_year": x["turnover"].sum() / years,
            }
            if name != NAME and not name.startswith("Check"):
                gaps[period, name] = bootstrap_sharpe_gap(
                    ours["excess"].to_numpy(),
                    x["excess"].to_numpy(),
                    inf["bootstrap_reps"],
                    inf["mean_block"],
                    inf["seed"],
                )
    trials = pd.read_csv(REPORTS / "research_versions.csv")["dev_sharpe"].to_numpy()
    dsr = deflated_sharpe(books[NAME].loc[:"2012", "excess"].to_numpy(), trials)

    names = ["period", "portfolio"]
    results, intervals = pd.DataFrame(rows).T, pd.DataFrame(gaps).T
    results.round(4).to_csv(REPORTS / "allocation_performance.csv", index_label=names)
    intervals.round(4).to_csv(REPORTS / "allocation_inference.csv", index_label=names)
    (REPORTS / "allocation_deflated_sharpe.json").write_text(json.dumps(dsr, indent=2) + "\n")
    daily = pd.concat({k: v["net"] for k, v in books.items() if "Check" not in k}, axis=1)
    weights = books[NAME][list(target.columns)].add_prefix("weight_")
    daily.join(weights).round(8).to_csv(REPORTS / "allocation_daily.csv")
    print(results.round(3).to_string())
    print(intervals.round(3).to_string(), dsr, sep="\n")


if __name__ == "__main__":
    main()
