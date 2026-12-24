"""Run everything in PROTOCOL.md and write it to reports/. Takes a few minutes."""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from regime_detection.backtest import sharpe, summarise
from regime_detection.data import build_features, load_prices
from regime_detection.experiment import (
    ROOT,
    backtest_target,
    benchmark_targets,
    load_config,
    override,
    regime_target,
    run_walk_forward,
)
from regime_detection.hmm import RegimeHMM
from regime_detection.stats import bootstrap_sharpe_gap, circular_shift_pvalue

REPORTS = ROOT / "reports"
PERIODS = {
    "Full walk-forward (2000 on)": ("2000", None),
    "Original test window (2018-2023)": ("2018", "2023"),
    "Holdout (2024 on)": ("2024", None),
}
SENSITIVITIES: dict[str, dict[str, object]] = {
    "Primary": {},
    "Execution lag 2 days": {"strategy.execution_lag": 2},
    "Costs 0 bps": {"strategy.cost_bps": 0.0},
    "Costs 10 bps": {"strategy.cost_bps": 10.0},
    "Quarterly refits": {"walk_forward.refit": "QE"},
    "10-year rolling window": {"walk_forward.train_window_years": 10},
    "10-day volatility": {"features.volatility_window": 10},
    "21-day volatility": {"features.volatility_window": 21},
    "Returns only": {"features.columns": ["log_return"]},
    "3 states (1, 0.5, 0)": {
        "model.n_states": 3,
        "strategy.regime_weights": [1.0, 0.5, 0.0],
    },
    "Probability weighting": {"strategy.weighting": "prob"},
}


def run_strategy(changes: dict[str, object]) -> pd.DataFrame:
    config = override(load_config(), changes)
    prices = load_prices(ROOT / config["data"]["path"])
    probs = run_walk_forward(config, prices).probabilities
    s = config["strategy"]
    return backtest_target(
        config, prices, regime_target(probs, s["weighting"], s["regime_weights"])
    )


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    config = load_config()
    prices = load_prices(ROOT / config["data"]["path"])
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        runs = dict(
            zip(SENSITIVITIES, pool.map(run_strategy, SENSITIVITIES.values()), strict=True)
        )
    primary = runs["Primary"]
    books = {"HMM regime strategy": primary} | {
        name: backtest_target(config, prices, target)
        for name, target in benchmark_targets(prices, config, primary.index).items()
    }
    hold = books["Buy and hold"]

    performance = pd.DataFrame(
        {
            (period, name): summarise(book.loc[a:b])
            for period, (a, b) in PERIODS.items()
            for name, book in books.items()
        }
    ).T
    performance.round(4).to_csv(REPORTS / "performance.csv", index_label=["period", "strategy"])

    inf = config["inference"]
    cost = config["strategy"]["cost_bps"] / 1e4
    inference = {}
    for period, (a, b) in PERIODS.items():
        s, h = primary.loc[a:b], hold.loc[a:b]
        asset_excess = (prices["asset"] - prices["cash"]).loc[s.index].to_numpy()
        inference[period] = {
            "days": len(s),
            "strategy_sharpe": sharpe(s["excess"]),
            "buy_and_hold_sharpe": sharpe(h["excess"]),
            "ratio": sharpe(s["excess"]) / sharpe(h["excess"]),
            **bootstrap_sharpe_gap(
                s["excess"].to_numpy(),
                h["excess"].to_numpy(),
                inf["bootstrap_reps"],
                inf["mean_block"],
                inf["seed"],
            ),
            "timing_pvalue": circular_shift_pvalue(s["position"].to_numpy(), asset_excess, cost),
        }
    pd.DataFrame(inference).T.round(4).to_csv(REPORTS / "inference.csv", index_label="period")

    table = {}
    for name, book in runs.items():
        row = {}
        for period, (a, b) in PERIODS.items():
            s = sharpe(book.loc[a:b, "excess"])
            row[f"{period}: Sharpe"] = s
            row[f"{period}: ratio"] = s / sharpe(hold.loc[a:b, "excess"])
        table[name] = row | {"turnover_per_year": summarise(book)["turnover_per_year"]}
    pd.DataFrame(table).T.round(3).to_csv(REPORTS / "sensitivity.csv", index_label="variant")

    result = run_walk_forward(config, prices)
    feats = build_features(prices, config["features"]["volatility_window"])
    regimes = []
    for last_day, m in result.models.items():
        p = m.params_
        mean = p.means * m.std_ + m.mean_
        sd = np.sqrt(np.array([np.diag(c) for c in p.covs])) * m.std_
        regimes.append(
            {
                "trained_to": last_day.date(),
                "calm_mean_daily_return": mean[0, 0],
                "stressed_mean_daily_return": mean[1, 0],
                "calm_daily_sd": sd[0, 0],
                "stressed_daily_sd": sd[1, 0],
                "p_stay_calm": p.trans[0, 0],
                "p_stay_stressed": p.trans[1, 1],
            }
        )
    pd.DataFrame(regimes).round(6).to_csv(REPORTS / "fitted_parameters.csv", index=False)

    first_train = feats[: config["walk_forward"]["first_test_date"]].iloc[:-1]
    x = first_train[config["features"]["columns"]].to_numpy()
    bic = {k: RegimeHMM(n_states=k).fit(x).bic(len(x)) for k in (1, 2, 3, 4)}
    (REPORTS / "bic_first_training_window.json").write_text(json.dumps(bic, indent=2) + "\n")

    daily = pd.concat(
        {"p_stressed": result.probabilities[1]}
        | {name: book["net"] for name, book in books.items()},
        axis=1,
    )
    daily["position"] = primary["position"]
    daily.round(8).to_csv(REPORTS / "daily.csv")

    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(performance.round(3), pd.DataFrame(inference).round(3), sep="\n\n")
        print(pd.DataFrame(table).T.round(2).to_string(), bic, sep="\n\n")


if __name__ == "__main__":
    main()
