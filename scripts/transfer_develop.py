"""Stage 1 of INTERNATIONAL_PLAN.md: choose a version on US data to 1995."""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import pandas as pd

from regime_detection.allocation import load_assets
from regime_detection.backtest import sharpe
from regime_detection.experiment import ROOT
from regime_detection.transfer import (
    CONTROLS,
    Version,
    all_versions,
    control_exposures,
    exposures,
    fit_schedule,
    market_features,
    neighbours,
    pool,
    simulate,
)

START, END = "1936", "1995"


def score_books(targets: dict[str, pd.DataFrame], data: pd.DataFrame, key: object) -> dict:
    books = {
        m: simulate(t.loc[START:, key], data[m], data["cash"]) for m, t in targets.items()
    }
    hold = {m: (data[m] - data["cash"]).loc[b.index] for m, b in books.items()}
    industries = [m for m in books if m != "market"]
    row = {}
    for name, members in (("market", ["market"]), ("industries", industries)):
        ours = sharpe(pool({m: books[m]["excess"] for m in members}))
        base = sharpe(pool({m: hold[m] for m in members}))
        row |= {f"{name}_sharpe": ours, f"{name}_hold": base, f"{name}_ratio": ours / base}
    gains = [row[f"{n}_sharpe"] - row[f"{n}_hold"] for n in ("market", "industries")]
    row["gain"] = sum(gains) / 2
    market = books["market"]
    row["turnover"] = market["turnover"].sum() / (len(market) / 252)
    row["exposure"] = market["position"].mean()
    return row


def run_hmm(spec: tuple[bool, int]) -> list[tuple[Version, dict]]:
    data = load_assets(ROOT / "data/us_1926_daily.csv")[:END]
    feats = {m: market_features(data[m], data["cash"]) for m in data.columns if m != "cash"}
    versions = [v for v in all_versions() if (v.trend_input, v.n_states) == spec]
    models = fit_schedule(feats["market"], *spec, int(START), int(END))
    targets = {m: exposures(f, models, versions) for m, f in feats.items()}
    return [(v, score_books(targets, data, v)) for v in versions]


def run_controls() -> dict[str, dict]:
    data = load_assets(ROOT / "data/us_1926_daily.csv")[:END]
    targets = {
        m: control_exposures(market_features(data[m], data["cash"]))
        for m in data.columns
        if m != "cash"
    }
    return {c: score_books(targets, data, c) for c in CONTROLS}


def main() -> None:
    specs = [(trend, k) for trend in (False, True) for k in (2, 3)]
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as workers:
        rows = dict(r for group in workers.map(run_hmm, specs) for r in group)
    pool_of = list(rows)
    score = {
        v: pd.Series([rows[n]["gain"] for n in [v, *neighbours(v, pool_of)]]).mean() for v in rows
    }
    winner = max(score, key=score.get)
    controls = run_controls()
    best = max(controls, key=lambda c: controls[c]["gain"])
    table = pd.DataFrame([asdict(v) | rows[v] | {"score": score[v]} for v in rows])
    table = table.sort_values("score", ascending=False)
    table.round(4).to_csv(ROOT / "reports/transfer_versions.csv", index=False)
    pd.DataFrame(controls).T.round(4).to_csv(
        ROOT / "reports/transfer_controls.csv", index_label="control"
    )
    choice = {"version": asdict(winner), "control": best}
    (ROOT / "reports/transfer_choice.json").write_text(json.dumps(choice, indent=2) + "\n")
    print(table.round(3).to_string(), pd.DataFrame(controls).T.round(3), choice, sep="\n\n")


if __name__ == "__main__":
    main()
