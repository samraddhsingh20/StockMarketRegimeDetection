"""Round 6 of MOMENTUM_PLAN.md: the version of round 5, unchanged, on six emerging markets, once."""

import pandas as pd
from momentum_cross_test import run

from regime_detection.experiment import ROOT
from regime_detection.momentum import (
    kelly_exposure,
    load_regions,
    momentum_features,
    regime_forecasts,
)

FIRST, LAST = 1995, 2026
COUNTRIES = {c: c.capitalize() for c in ("india", "taiwan", "indonesia", "poland", "brazil")} | {
    "saudi": "Saudi Arabia"
}
STRICT = 99.0  # fifth single-shot test in this repository


def country_factor(country: str) -> pd.DataFrame:
    raw = pd.read_csv(
        ROOT / "data/emerging_momentum_daily.csv", index_col="date", parse_dates=True
    )
    names = {f"{country}_{k}": k for k in ("momentum", "market")}
    return raw[list(names)].rename(columns=names).dropna()


def exposures(job: tuple) -> pd.Series:
    country, spec = job
    us = momentum_features(load_regions(ROOT / "data")["us"])
    features = momentum_features(country_factor(country))
    return kelly_exposure(regime_forecasts(us, features, spec, FIRST, LAST))


def main() -> None:
    table, pooled = run(COUNTRIES, country_factor, exposures, STRICT, "Six countries, equal risk")
    table.to_csv(ROOT / "reports/momentum_emerging_test.csv", index_label="measure")
    pooled.round(8).to_csv(ROOT / "reports/momentum_daily_emerging.csv")
    print(table.to_string())


if __name__ == "__main__":
    main()
