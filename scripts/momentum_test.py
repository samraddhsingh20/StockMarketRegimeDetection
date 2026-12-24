"""Stage 2 of MOMENTUM_PLAN.md: the fixed version on other regions, then the US from 1990."""

import itertools
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from regime_detection.backtest import sharpe
from regime_detection.experiment import ROOT, load_config
from regime_detection.momentum import (
    CHOSEN,
    CHOSEN_CONTROL,
    Spec,
    average,
    controls,
    kelly_exposure,
    load_regions,
    momentum_features,
    regime_forecasts,
    simulate,
)
from regime_detection.stats import bootstrap_sharpe_gap

REPORTS = ROOT / "reports"
FIRST, LAST = 1990, 2025
STRICT = 100 - 5 / 3  # third single-shot test in this repository
ABROAD = ("europe", "japan", "asia_pacific")
HMM, CONTROL, HOLD = "HMM", "Volatility scaling", "Unmanaged momentum"


def forecast(job: tuple[str, Spec]) -> pd.DataFrame:
    region, spec = job
    data = load_regions(ROOT / "data")
    us = momentum_features(data["us"])
    target = us if region == "us" else momentum_features(data[region])
    return regime_forecasts(us, target, spec, FIRST, LAST)


def drawdown(excess: pd.Series) -> float:
    wealth = (1 + excess).cumprod()
    return float((wealth / wealth.cummax().clip(lower=1) - 1).min())


def main() -> None:
    data = load_regions(ROOT / "data")
    jobs = list(itertools.product((*ABROAD, "us"), CHOSEN))
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(4, mp_context=spawn) as workers:
        forecasts = dict(zip(jobs, workers.map(forecast, jobs), strict=True))
    books: dict[str, pd.DataFrame] = {}
    by_region, first_rule = {}, {}
    for region in (*ABROAD, "us"):
        factor = data[region]["momentum"]
        target = average(kelly_exposure(forecasts[region, s]) for s in CHOSEN)
        rules = controls(momentum_features(data[region]))
        ours = simulate(target, factor)
        first_rule[region] = rules[CHOSEN_CONTROL].dropna().index[0]
        series = {HMM: ours["excess"]}
        for name, w in rules.items():
            series[name.capitalize()] = simulate(w.loc[target.index], factor)["excess"]
        series[HOLD] = factor.loc[target.index]
        books[region] = pd.DataFrame(series)
        by_region[region] = {f"{k} sharpe": sharpe(v) for k, v in books[region].items()} | {
            "exposure": ours["position"].mean(),
            "turnover": ours["turnover"].sum() / (len(ours) / 252),
        }
    assert CONTROL == CHOSEN_CONTROL.capitalize()
    pooled = pd.DataFrame(
        {m: pd.DataFrame({r: books[r][m] for r in ABROAD}).mean(axis=1) for m in books["us"]}
    )
    inf = load_config()["inference"]
    boot = (inf["bootstrap_reps"], inf["mean_block"], inf["seed"])
    rows = {}
    starts = {
        "3 regions outside the US": max(first_rule[r] for r in ABROAD),
        "US from 1990": books["us"].index[0],
    }
    for name, s in {"3 regions outside the US": pooled, "US from 1990": books["us"]}.items():
        row = {"days": len(s), "first": s.index[0].date(), "last": s.index[-1].date()}
        for m in s:
            row |= {f"{m}: sharpe": sharpe(s[m]), f"{m}: ratio": sharpe(s[m]) / sharpe(s[HOLD])}
            row[f"{m}: drawdown"] = drawdown(s[m])
        # The rule without an HMM needs one more year of history, so compare the two from its start.
        # Correction made after the test: it first counted that year as zero return for the rule.
        both = s.loc[starts[name] :]
        row |= {f"{m}, common days: sharpe": sharpe(both[m]) for m in (HMM, CONTROL, HOLD)}
        for label, other, days in (
            ("vs unmanaged", HOLD, s),
            ("vs volatility scaling", CONTROL, both),
        ):
            g = bootstrap_sharpe_gap(days[HMM].to_numpy(), days[other].to_numpy(), *boot)
            row |= {f"HMM {label}: {k}": g[k] for k in ("gap", "gap_low", "gap_high")}
            pair = days[HMM].to_numpy(), days[other].to_numpy()
            strict = bootstrap_sharpe_gap(*pair, *boot, STRICT)
            row |= {f"HMM {label}: {k}, strict": strict[k] for k in ("gap_low", "gap_high")}
        rows[name] = row
    table = pd.DataFrame(rows)
    table = table.map(lambda v: round(v, 4) if isinstance(v, float | np.floating) else v)
    table.to_csv(REPORTS / "momentum_test.csv", index_label="measure")
    regions = pd.DataFrame(by_region).T
    regions.round(4).to_csv(REPORTS / "momentum_by_region.csv", index_label="region")
    pooled.round(8).to_csv(REPORTS / "momentum_daily_abroad.csv")
    books["us"].round(8).to_csv(REPORTS / "momentum_daily_us.csv")
    print(table.to_string(), regions.round(2).to_string(), sep="\n\n")


if __name__ == "__main__":
    main()
