"""Attempts to break the round 6 result, made after the test. Nothing changed because of them."""

import itertools
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from momentum_emerging_test import COUNTRIES, country_factor, exposures

import regime_detection.momentum as momentum
from regime_detection.backtest import sharpe
from regime_detection.experiment import ROOT
from regime_detection.momentum import (
    CHOSEN,
    CHOSEN_CONTROL,
    average,
    controls,
    momentum_features,
    risk_weight,
    simulate,
    smooth,
)

HMM, CONTROL, HOLD = "HMM", "Volatility scaling", "Unmanaged momentum"


def newey_west(y: np.ndarray, x: np.ndarray, lags: int = 21) -> tuple[np.ndarray, np.ndarray]:
    """Regression of y on x with an intercept: coefficients and t-statistics."""
    x = np.column_stack([np.ones(len(y)), x])
    beta = np.linalg.solve(x.T @ x, x.T @ y)
    u = (y - x @ beta)[:, None] * x
    s = u.T @ u
    for k in range(1, lags + 1):
        g = u[k:].T @ u[:-k]
        s += (1 - k / (lags + 1)) * (g + g.T)
    inv = np.linalg.inv(x.T @ x)
    return beta, beta / np.sqrt(np.diag(inv @ s @ inv))


def main() -> None:
    jobs = list(itertools.product(COUNTRIES, CHOSEN))
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("spawn")) as workers:
        done = dict(zip(jobs, workers.map(exposures, jobs), strict=True))
    data = {c: country_factor(c) for c in COUNTRIES}
    targets = {
        c: pd.DataFrame(
            {
                HMM: smooth(average(done[c, s] for s in CHOSEN)),
                CONTROL: smooth(controls(momentum_features(data[c]))[CHOSEN_CONTROL].dropna()),
            }
        ).dropna()
        for c in COUNTRIES
    }
    size = {c: risk_weight(data[c]).loc[targets[c].index] for c in COUNTRIES}

    def pool(column: str, lag: int = 2, cost: float = 0.002, move: int = 0) -> pd.Series:
        momentum.LAG, momentum.COST = lag, cost
        books = {}
        for c, t in targets.items():
            w = pd.Series(np.roll(t[column].to_numpy(), move % len(t)), t.index)
            books[c] = simulate(w, data[c]["momentum"])["excess"] * size[c]
        return pd.DataFrame(books).mean(axis=1)

    plain = {c: data[c]["momentum"].loc[t.index] * size[c] for c, t in targets.items()}
    hold = pd.DataFrame(plain).mean(axis=1)
    ours, rule = pool(HMM), pool(CONTROL)
    rows = []

    def add(check: str, a: pd.Series, b: pd.Series, h: pd.Series) -> None:
        s = [sharpe(v) for v in (a, b, h)]
        rows.append([check, *s, s[0] / s[2], s[1] / s[2]])

    add("as tested", ours, rule, hold)
    for bps in (0, 40, 60, 100):
        add(f"{bps} bps per unit", pool(HMM, 2, bps / 1e4), pool(CONTROL, 2, bps / 1e4), hold)
    for lag in (1, 5, 10, 21):
        add(f"signal used {lag} days later", pool(HMM, lag), pool(CONTROL, lag), hold)
    for span in ("1999:2026", "1998:2007", "2008:2009", "2010:2019", "2020:2026", "2010:2026"):
        part = slice(*span.split(":"))
        add(span.replace(":", "-"), ours[part], rule[part], hold[part])
    keep = ~hold.index.year.isin((2008, 2009))
    add("without 2008-2009", ours[keep], rule[keep], hold[keep])
    for out in COUNTRIES:
        def rest(kind: dict, skip: str = out) -> pd.Series:
            return pd.DataFrame({c: v for c, v in kind.items() if c != skip}).mean(axis=1)

        momentum.LAG, momentum.COST = 2, 0.002
        single = [
            {c: simulate(t[k], data[c]["momentum"])["excess"] * size[c] for c, t in targets.items()}
            for k in (HMM, CONTROL)
        ]
        add(f"without {COUNTRIES[out]}", rest(single[0]), rest(single[1]), rest(plain))
    columns = ["check", HMM, CONTROL, HOLD, "HMM ratio", "Volatility scaling ratio"]
    table = pd.DataFrame(rows, columns=columns)
    table.round(4).to_csv(ROOT / "reports/momentum_checks.csv", index=False)
    print(table.round(3).to_string(index=False))

    # Placebo: slide the exposures along time, which keeps their size and trading.
    moves = range(126, min(len(t) for t in targets.values()) - 125, 21)
    slid = np.array([sharpe(pool(HMM, move=m)) for m in moves])
    held = pd.concat([simulate(t[HMM], data[c]["momentum"]) for c, t in targets.items()])
    alpha, t_stat = newey_west(ours.to_numpy(), hold.to_numpy())
    both, t_both = newey_west(ours.to_numpy(), np.column_stack([hold, rule]))
    wealth = {k: (1 + v).cumprod() for k, v in ((HMM, ours), (CONTROL, rule), (HOLD, hold))}
    facts = {
        "slides_as_good": float((1 + (slid >= sharpe(ours)).sum()) / (1 + len(slid))),
        "slides": len(slid),
        "best_slide_sharpe": slid.max(),
        "average_exposure": held["position"].mean(),
        "turnover_per_year": held["turnover"].sum() / (len(held) / 252),
        "alpha_vs_unmanaged": alpha[0] * 252,
        "alpha_vs_unmanaged_t": t_stat[0],
        "beta": alpha[1],
        "alpha_vs_unmanaged_and_volatility": both[0] * 252,
        "alpha_vs_unmanaged_and_volatility_t": t_both[0],
    } | {f"drawdown_{k}": float((w / w.cummax() - 1).min()) for k, w in wealth.items()}
    facts |= {f"return_{k}": v.mean() * 252 for k, v in ((HMM, ours), (HOLD, hold))}
    facts |= {f"volatility_{k}": v.std() * 252**0.5 for k, v in ((HMM, ours), (HOLD, hold))}
    out = pd.Series(facts, name="value").round(4)
    out.to_csv(ROOT / "reports/momentum_facts.csv", index_label="measure")
    print(out.to_string())


if __name__ == "__main__":
    main()
