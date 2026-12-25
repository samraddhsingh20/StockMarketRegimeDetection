"""After round 6: charge both sides for trading every share and for borrowing the shorts.

Usage: python scripts/momentum_costs.py RAW_DIR   (see build_emerging.py)
"""

import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from build_emerging import COUNTRIES as READERS
from build_emerging import panel
from momentum_emerging_test import COUNTRIES, country_factor, exposures

from regime_detection.backtest import sharpe
from regime_detection.experiment import ROOT, load_config
from regime_detection.momentum import (
    CHOSEN,
    average,
    controls,
    cross_weights,
    momentum_features,
    risk_weight,
    simulate,
    smooth,
)
from regime_detection.stats import bootstrap_sharpe_gap

HOLD, HMM, RULE = "unmanaged", "hmm", "trend and volatility rule"
FORMATIONS = {"re-formed daily, as tested": 1, "spread over 21 days": 21}


def book(job: tuple[str, Path, pd.Series, pd.Series]) -> pd.DataFrame:
    """Gross return, value traded and value short per day, for each strategy and formation."""
    country, raw, hmm_target, rule_target = job
    returns, eligible = panel(READERS[country](raw / country))
    days = hmm_target.index
    factor = country_factor(country)["momentum"]
    size = risk_weight(country_factor(country)).loc[days]
    exposure = {
        HOLD: pd.Series(1.0, days),
        HMM: simulate(hmm_target, factor)["position"],
        RULE: simulate(rule_target, factor)["position"],
    }
    weights = cross_weights(returns, eligible).fillna(0.0)
    earned = returns.fillna(0.0).loc[days].to_numpy()
    out = {}
    for label, span in FORMATIONS.items():
        held = weights.rolling(span, min_periods=1).mean().shift(1).loc[days].to_numpy()
        for name, e in exposure.items():
            w = held * e.to_numpy()[:, None]
            before = np.vstack([np.zeros(w.shape[1]), w[:-1] * (1 + earned[:-1])])
            out[label, name, "gross"] = (w * earned).sum(axis=1) * size
            out[label, name, "traded"] = np.abs(w - before).sum(axis=1) * size
            out[label, name, "short"] = -np.minimum(w, 0).sum(axis=1) * size
            out[label, name, "units"] = np.abs(w - before).sum(axis=1)
    return pd.DataFrame(out, index=days)


def main() -> None:
    raw = Path(sys.argv[1])
    jobs = list(itertools.product(COUNTRIES, CHOSEN))
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as workers:
        done = dict(zip(jobs, workers.map(exposures, jobs), strict=True))
    work = []
    for c in COUNTRIES:
        rules = controls(momentum_features(country_factor(c)))
        both = pd.DataFrame(
            {
                HMM: smooth(average(done[c, s] for s in CHOSEN)),
                RULE: smooth(rules["market trend + volatility scaling"].dropna()),
                "both exist": rules["volatility scaling"],
            }
        ).dropna()
        work.append((c, raw, both[HMM], both[RULE]))
    with ProcessPoolExecutor(2, mp_context=get_context("spawn")) as workers:
        books = dict(zip(COUNTRIES, workers.map(book, work), strict=True))
    pooled = pd.concat(books).groupby(level=1).mean().sort_index(axis=1)

    def net(label: str, name: str, bps: float, borrow: float) -> pd.Series:
        b = pooled[label, name]
        return b["gross"] - b["traded"] * bps / 1e4 - b["short"] * borrow / 252

    rows = []
    for label, borrow, bps in itertools.product(
        FORMATIONS, (0.0, 0.02, 0.05, 0.10), (0, 5, 10, 20, 30, 50)
    ):
        s = {n: sharpe(net(label, n, bps, borrow)) for n in (HMM, RULE, HOLD)}
        ratio = s[HMM] / s[HOLD] if s[HOLD] >= 0.2 else np.nan
        rows.append(
            {"factor": label, "borrow_per_year": borrow, "bps_per_trade": bps, **s, "ratio": ratio}
        )
    table = pd.DataFrame(rows)
    table.round(4).to_csv(ROOT / "reports/momentum_costs.csv", index=False)
    print(table.round(2).to_string(index=False))

    inf = load_config()["inference"]
    boot = (inf["bootstrap_reps"], inf["mean_block"], inf["seed"])
    gaps = {}
    for label, (bps, borrow), other in itertools.product(
        FORMATIONS, ((0, 0.0), (10, 0.02), (20, 0.05)), (HOLD, RULE)
    ):
        pair = [net(label, n, bps, borrow).to_numpy(float) for n in (HMM, other)]
        g = bootstrap_sharpe_gap(*pair, *boot)
        gaps[label, bps, borrow, other] = {k: g[k] for k in ("gap", "gap_low", "gap_high")}
    names = ["factor", "bps_per_trade", "borrow_per_year", "hmm_minus"]
    gap_table = pd.DataFrame(gaps).T.rename_axis(names)
    gap_table.round(4).to_csv(ROOT / "reports/momentum_cost_gaps.csv")
    print(gap_table.round(2).to_string())

    zero = {}
    for label, name, borrow in itertools.product(FORMATIONS, (HMM, RULE, HOLD), (0.0, 0.05)):
        b = pooled[label, name]
        left = b["gross"].mean() - b["short"].mean() * borrow / 252
        zero[label, name, borrow] = {
            "breakeven_bps": left / b["traded"].mean() * 1e4,
            "traded_per_year": b["units"].mean() * 252,
        }
    limits = pd.DataFrame(zero).T.rename_axis(["factor", "strategy", "borrow_per_year"])
    limits.round(2).to_csv(ROOT / "reports/momentum_breakeven.csv")
    print(limits.round(1).to_string())


if __name__ == "__main__":
    main()
