"""Development for round 5: 60 ways to trade less, on all momentum data already used."""

import itertools
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import regime_detection.momentum as momentum
from regime_detection.backtest import sharpe
from regime_detection.experiment import ROOT
from regime_detection.momentum import (
    CHOSEN,
    CHOSEN_CONTROL,
    average,
    controls,
    kelly_exposure,
    load_regions,
    momentum_features,
    regime_forecasts,
    simulate,
    smooth,
)

ABROAD = ("europe", "japan", "asia_pacific")
SAMPLES = {"US 1936-1989": ("us", 1936, 1989), "US 1990-2025": ("us", 1990, 2025)} | {
    r: (r, 1990, 2025) for r in ABROAD
}


def exposures(job: tuple) -> pd.DataFrame:
    (region, first, last), spec = job
    data = load_regions(ROOT / "data")
    us, target = (momentum_features(data[r][: str(last)]) for r in ("us", region))
    return kelly_exposure(regime_forecasts(us, target, spec, first, last))


def main() -> None:
    data = load_regions(ROOT / "data")
    jobs = list(itertools.product(SAMPLES.values(), CHOSEN))
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("spawn")) as workers:
        done = dict(zip(jobs, workers.map(exposures, jobs), strict=True))
    targets = {}
    for name, sample in SAMPLES.items():
        rule = controls(momentum_features(data[sample[0]]))[CHOSEN_CONTROL]
        both = {"hmm": average(done[sample, s] for s in CHOSEN), "volatility": rule}
        targets[name] = pd.DataFrame(both).dropna().assign(half_each=lambda d: d.mean(axis=1))
    rows = []
    for signal, span, band in itertools.product(
        ("hmm", "volatility", "half_each"), (1, 5, 10, 21, 42), (0.1, 0.2, 0.3, 0.5)
    ):
        momentum.BAND = band
        books, hold = {}, {}
        for name, t in targets.items():
            factor = data[SAMPLES[name][0]]["momentum"]
            books[name] = simulate(smooth(t[signal], span), factor)
            hold[name] = factor.loc[t.index]
        pool = pd.DataFrame({r: books[r]["excess"] for r in ABROAD}).mean(axis=1)
        pairs = {n: (books[n]["excess"], hold[n]) for n in ("US 1936-1989", "US 1990-2025")}
        pairs["abroad"] = (pool, pd.DataFrame({r: hold[r] for r in ABROAD}).mean(axis=1))
        row = {"signal": signal, "smoothing_days": span, "band": band}
        row |= {f"{n} ratio": sharpe(a) / sharpe(b) for n, (a, b) in pairs.items()}
        row["mean_gain"] = np.mean([sharpe(a) - sharpe(b) for a, b in pairs.values()])
        eu = books["europe"]["turnover"]
        rows.append(row | {"turnover": eu.sum() / (len(eu) / 252)})
    table = pd.DataFrame(rows).sort_values("mean_gain", ascending=False)
    table.round(4).to_csv(ROOT / "reports/momentum_refinements.csv", index=False)
    print(table.head(10).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
