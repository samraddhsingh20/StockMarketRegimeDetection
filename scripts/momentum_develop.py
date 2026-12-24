"""Stage 1 of MOMENTUM_PLAN.md: every version tried, on US momentum from 1936 to 1989 only."""

import itertools
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from regime_detection.backtest import sharpe
from regime_detection.experiment import ROOT
from regime_detection.momentum import (
    INPUTS,
    Spec,
    average,
    controls,
    kelly_exposure,
    load_regions,
    momentum_features,
    regime_forecasts,
    simulate,
    volatility_ratio,
)

FIRST, LAST = 1936, 1989


def forecast(spec: Spec) -> pd.DataFrame:
    us = load_regions(ROOT / "data")["us"][: str(LAST)]
    features = momentum_features(us)
    return regime_forecasts(features, features, spec, FIRST, LAST)


def signals(f: pd.DataFrame, ratio: pd.Series, cap: float) -> dict[str, pd.Series]:
    scale, hold = ratio.clip(upper=cap), (f["mean"] > 0).astype(float)
    steady = f["mean"] / f["mean"].expanding(252).mean()
    return {
        "avoid most volatile": 1 - f["p_most_volatile"],
        "avoid worst mean": 1 - f["p_worst_mean"],
        "positive forecast": hold,
        "kelly": kelly_exposure(f, cap),
        "hmm volatility": (f["usual_vol"] / f["var"] ** 0.5).clip(upper=cap),
        "avoid most volatile, scaled": (1 - f["p_most_volatile"]) * scale,
        "avoid worst mean, scaled": (1 - f["p_worst_mean"]) * scale,
        "positive forecast, scaled": hold * scale,
        "mean over realised variance": (steady.clip(lower=0) * ratio**2).clip(upper=cap),
    }


def combinations(f: dict[Spec, pd.DataFrame]) -> dict[str, pd.Series]:
    """Second pass: averages and short positions, around the best single inputs."""
    two, three = "own+market trend+market vol", "all"
    a, b, c, d = (f[Spec(i, k)] for i in (two, three) for k in (2, 3))
    kelly = [kelly_exposure(v) for v in (a, b, c, d)]
    hold = [(v["mean"] > 0).astype(float) for v in (a, b, c, d)]

    def short(v: pd.DataFrame, floor: float) -> pd.Series:
        return (v["mean"] / v["var"] / v["usual_kelly"]).clip(floor, 1.5)

    return {
        "kelly, 2 and 3 regimes": average(kelly[:2]),
        "kelly, all four": average(kelly),
        "kelly, short to -0.5": short(a, -0.5),
        "kelly, short to -1": short(a, -1),
        "kelly, 2 and 3 regimes, short to -1": average([short(a, -1), short(b, -1)]),
        "positive, 2 and 3 regimes": average(hold[:2]),
        "positive, all four": average(hold),
        "long or short by sign": 2 * hold[0] - 1,
        "kelly and positive, all four": average(kelly + hold),
    }


def main() -> None:
    specs = [Spec(i, k) for i, k in itertools.product(INPUTS, (2, 3))]
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(4, mp_context=spawn) as workers:
        forecasts = dict(zip(specs, workers.map(forecast, specs), strict=True))
    us = load_regions(ROOT / "data")["us"][: str(LAST)]
    features, factor = momentum_features(us), us["momentum"]
    days = forecasts[specs[0]].index
    base = sharpe(factor.loc[days])
    rows = []

    def add(kind: str, inputs: str, states: object, rule: str, cap: float, w: pd.Series) -> None:
        book = simulate(w.loc[days], factor)
        rows.append(
            {
                "kind": kind, "inputs": inputs, "states": states, "rule": rule, "cap": cap,
                "sharpe": sharpe(book["excess"]), "ratio": sharpe(book["excess"]) / base,
                "exposure": book["position"].mean(),
                "turnover": book["turnover"].sum() / (len(days) / 252),
            }
        )  # fmt: skip

    ratio = volatility_ratio(features).loc[days]
    for cap in (1.5, 3.0):
        for name, w in controls(features, cap).items():
            add("control", "", "", name, cap, w)
        for s, f in forecasts.items():
            for name, w in signals(f, ratio, cap).items():
                add("hmm", s.inputs, s.n_states, name, cap, w)
    for name, w in combinations(forecasts).items():
        add("hmm combination", "", "", name, 1.5, w)
    table = pd.DataFrame(rows).sort_values("sharpe", ascending=False)
    table.round(4).to_csv(ROOT / "reports/momentum_versions.csv", index=False)
    print(f"{len(table)} versions, {len(days)} days, factor alone {base:.3f}")
    print(table.head(12).round(3).to_string(index=False))
    print(table[table["kind"] == "control"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
