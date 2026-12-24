"""Stage 1 of RESEARCH_PLAN.md: search on 1998-2012 only. Later data is dropped on loading."""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import pandas as pd

from regime_detection.allocation import (
    EWMA_DECAY,
    FIRST_TEST,
    Spec,
    all_specs,
    blend_forecasts,
    ewma_forecast,
    hmm_forecast,
    load_assets,
    neighbours,
    simulate,
    target_weights,
)
from regime_detection.backtest import sharpe
from regime_detection.experiment import ROOT


def run_group(group: tuple[tuple[int, str, int], list[Spec]]) -> list[tuple[Spec, float, float]]:
    (n_assets, observations, n_states), specs = group
    data = load_assets(ROOT / "data/multi_asset_daily.csv")[:"2012"]
    plain = mixed = ewma_forecast(data, n_assets, EWMA_DECAY, FIRST_TEST)
    if observations != "none":
        plain = hmm_forecast(data, n_assets, observations, n_states, FIRST_TEST)
        mixed = blend_forecasts(plain, mixed)
    out = []
    for spec in specs:
        book = simulate(target_weights(data, spec, mixed if spec.blend else plain), data)
        years = len(book) / 252
        out.append((spec, sharpe(book["excess"]), book["turnover"].sum() / years))
    return out


def main() -> None:
    hmm, control = all_specs()
    groups: dict[tuple[int, str, int], list[Spec]] = {}
    for spec in hmm + control:
        groups.setdefault((spec.n_assets, spec.observations, spec.n_states), []).append(spec)
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        results = [row for rows in pool.map(run_group, groups.items()) for row in rows]
    dev = {spec: s for spec, s, _ in results}
    turnover = {spec: t for spec, _, t in results}
    score = {
        spec: pd.Series([dev[s] for s in [spec, *neighbours(spec, hmm)]]).mean() for spec in hmm
    }
    winner = max(score, key=score.get)
    table = pd.DataFrame(
        [
            asdict(s) | {"dev_sharpe": dev[s], "score": score.get(s), "turnover": turnover[s]}
            for s in hmm + control
        ]
    ).sort_values("score", ascending=False)
    table.round(4).to_csv(ROOT / "reports/research_versions.csv", index=False)
    (ROOT / "reports/research_winner.json").write_text(json.dumps(asdict(winner), indent=2) + "\n")
    print(table.head(12).round(3).to_string())
    print(table[table.observations == "none"].sort_values("dev_sharpe").tail(6).to_string())
    print("winner:", winner.label())


if __name__ == "__main__":
    main()
