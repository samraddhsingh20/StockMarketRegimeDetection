"""Round 5 of MOMENTUM_PLAN.md: the smoother version on index and currency momentum, once."""

import itertools
import multiprocessing
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from regime_detection.backtest import sharpe
from regime_detection.experiment import ROOT, load_config
from regime_detection.momentum import (
    CHOSEN,
    CHOSEN_CONTROL,
    average,
    controls,
    cross_momentum,
    kelly_exposure,
    load_regions,
    momentum_features,
    regime_forecasts,
    risk_weight,
    simulate,
    smooth,
)
from regime_detection.stats import bootstrap_sharpe_gap

FIRST, LAST = 2005, 2026
GROUPS = {"index": "Stock indices", "fx": "Currencies"}
HMM, CONTROL, HOLD = "HMM", "Volatility scaling", "Unmanaged momentum"
STRICT = 100 - 5 / 4  # fourth single-shot test in this repository


def group_factor(group: str) -> pd.DataFrame:
    raw = pd.read_csv(ROOT / "data/global_markets_daily.csv", index_col=0, parse_dates=True)
    return cross_momentum(raw[[c for c in raw if c.startswith(f"{group}_")]])


def exposures(job: tuple) -> pd.Series:
    group, spec = job
    us = momentum_features(load_regions(ROOT / "data")["us"])
    f = regime_forecasts(us, momentum_features(group_factor(group)), spec, FIRST, LAST)
    return kelly_exposure(f)


def run(
    groups: dict[str, str],
    group_factor: Callable[[str], pd.DataFrame],
    exposures: Callable[[tuple], pd.Series],
    strict: float,
    pooled_name: str = "Both, equal risk",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Measures for the pool and each group, and the pooled daily returns."""
    jobs = list(itertools.product(groups, CHOSEN))
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("spawn")) as workers:
        done = dict(zip(jobs, workers.map(exposures, jobs), strict=True))
    books = {}
    for g, name in groups.items():
        data = group_factor(g)
        targets = pd.DataFrame(
            {
                HMM: smooth(average(done[g, s] for s in CHOSEN)),
                CONTROL: smooth(controls(momentum_features(data))[CHOSEN_CONTROL].dropna()),
            }
        ).dropna()
        size = risk_weight(data).loc[targets.index]
        series = {k: simulate(targets[k], data["momentum"])["excess"] * size for k in targets}
        series[HOLD] = data["momentum"].loc[targets.index] * size
        books[name] = pd.DataFrame(series)
    pooled = pd.DataFrame({k: pd.DataFrame({g: b[k] for g, b in books.items()}).mean(axis=1)
                           for k in (HMM, CONTROL, HOLD)})  # fmt: skip
    inf = load_config()["inference"]
    boot = (inf["bootstrap_reps"], inf["mean_block"], inf["seed"])
    rows = {}
    for name, s in {pooled_name: pooled, **books}.items():
        row = {"days": len(s), "first": s.index[0].date(), "last": s.index[-1].date()}
        row |= {f"{k}: sharpe": round(sharpe(s[k]), 4) for k in s}
        for label, other in (("vs unmanaged", HOLD), ("vs volatility scaling", CONTROL)):
            for tag, level in (("", 95.0), (", strict", strict)):
                g = bootstrap_sharpe_gap(s[HMM].to_numpy(), s[other].to_numpy(), *boot, level)
                row |= {f"HMM {label}: {k}{tag}": round(g[k], 4)
                        for k in ("gap", "gap_low", "gap_high")}  # fmt: skip
        rows[name] = row
    return pd.DataFrame(rows), pooled


def main() -> None:
    table, pooled = run(GROUPS, group_factor, exposures, STRICT)
    table.to_csv(ROOT / "reports/momentum_cross_test.csv", index_label="measure")
    pooled.round(8).to_csv(ROOT / "reports/momentum_daily_cross.csv")
    print(table.to_string())


if __name__ == "__main__":
    main()
