"""Stage 2 of INTERNATIONAL_PLAN.md: the chosen version on 20 countries, then the US from 1996."""

import json

import pandas as pd

from regime_detection.allocation import load_assets
from regime_detection.backtest import sharpe
from regime_detection.experiment import ROOT, load_config
from regime_detection.stats import bootstrap_sharpe_gap
from regime_detection.transfer import (
    Version,
    control_exposures,
    exposures,
    fit_schedule,
    market_features,
    pool,
    simulate,
)

REPORTS = ROOT / "reports"
FIRST_YEAR = 1996
HMM, CONTROL, HOLD = "HMM", "Best control", "Buy and hold"


def drawdown(excess: pd.Series, cash: pd.Series) -> float:
    wealth = (1 + excess + cash.loc[excess.index]).cumprod()
    return float((wealth / wealth.cummax().clip(lower=1) - 1).min())


def main() -> None:
    choice = json.loads((REPORTS / "transfer_choice.json").read_text())
    version, control = Version(**choice["version"]), choice["control"]
    us = load_assets(ROOT / "data/us_1926_daily.csv")
    countries = pd.read_csv(
        ROOT / "data/country_etfs_daily.csv", parse_dates=["date"], index_col="date"
    )
    us_features = market_features(us["market"], us["cash"])
    models = fit_schedule(
        us_features, version.trend_input, version.n_states, FIRST_YEAR, us.index[-1].year
    )

    def books(asset: pd.Series, cash: pd.Series, start: str) -> dict[str, pd.DataFrame]:
        feats = market_features(asset, cash)
        hmm = exposures(feats, models, [version])[version].loc[start:]
        rule = control_exposures(feats)[control].loc[start:]
        days = hmm.index.intersection(rule.index)
        hold = pd.DataFrame({"excess": (asset - cash).loc[days], "position": 1.0, "turnover": 0.0})
        return {
            HMM: simulate(hmm.loc[days], asset, cash),
            CONTROL: simulate(rule.loc[days], asset, cash),
            HOLD: hold,
        }

    funds = [c for c in countries.columns if c != "cash"]
    by_fund = {f: books(countries[f], countries["cash"], "1998") for f in funds}
    tests = {
        "20 countries, 1998 to April 2020": (
            {
                k: pool({f: b[k]["excess"] for f, b in by_fund.items()})
                for k in (HMM, CONTROL, HOLD)
            },
            countries["cash"],
        ),
        "US, 1996 to October 2026": (
            {k: b["excess"] for k, b in books(us["market"], us["cash"], "1996").items()},
            us["cash"],
        ),
    }
    inf = load_config()["inference"]
    boot = (inf["bootstrap_reps"], inf["mean_block"], inf["seed"])
    rows = {}
    for name, (series, cash) in tests.items():
        rows[name] = {
            "days": len(series[HMM]),
            "hmm_sharpe": sharpe(series[HMM]),
            "control_sharpe": sharpe(series[CONTROL]),
            "hold_sharpe": sharpe(series[HOLD]),
            "hmm_ratio": sharpe(series[HMM]) / sharpe(series[HOLD]),
            "control_ratio": sharpe(series[CONTROL]) / sharpe(series[HOLD]),
            "hmm_drawdown": drawdown(series[HMM], cash),
            "control_drawdown": drawdown(series[CONTROL], cash),
            "hold_drawdown": drawdown(series[HOLD], cash),
        }
        for label, a, b in (
            ("hmm_vs_hold", HMM, HOLD),
            ("hmm_vs_control", HMM, CONTROL),
            ("control_vs_hold", CONTROL, HOLD),
        ):
            g = bootstrap_sharpe_gap(series[a].to_numpy(), series[b].to_numpy(), *boot)
            rows[name] |= {f"{label}_{k}": g[k] for k in ("gap", "gap_low", "gap_high")}
    summary = pd.DataFrame(rows)
    summary.round(4).to_csv(REPORTS / "transfer_test.csv", index_label="measure")
    table = pd.DataFrame(
        {
            f: {
                "hmm": sharpe(b[HMM]["excess"]),
                "control": sharpe(b[CONTROL]["excess"]),
                "hold": sharpe(b[HOLD]["excess"]),
                "hmm_exposure": b[HMM]["position"].mean(),
                "hmm_turnover": b[HMM]["turnover"].sum() / (len(b[HMM]) / 252),
            }
            for f, b in by_fund.items()
        }
    ).T
    table.round(4).to_csv(REPORTS / "transfer_by_country.csv", index_label="fund")
    pd.DataFrame(tests["20 countries, 1998 to April 2020"][0]).round(8).to_csv(
        REPORTS / "transfer_daily.csv"
    )
    print(summary.round(3).to_string(), table.round(2).to_string(), sep="\n\n")
    print("countries where the HMM beats holding:", int((table["hmm"] > table["hold"]).sum()))


if __name__ == "__main__":
    main()
