"""Check the C++ engine against the research code, then let it trade 2024 to 2026 by itself.

Usage: python scripts/ml_engine.py DATA_DIR MODELS_DIR FORECASTS_DIR

MODELS_DIR gets the quarterly models as text, fitted here if they are missing. Nothing about the
strategy is chosen here: every setting is the one already recorded in ml_second_look.csv.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from ml_build import load
from ml_develop import describe

from crypto_ml import portfolio as pf
from crypto_ml.features import Bars, panel
from crypto_ml.model import REFIT_MONTHS, SEEDS, Trees, labels, training_rows
from crypto_ml.native import Engine
from regime_detection.experiment import ROOT

START, END = "2024-01-01", "2026-12-25"


def fit_models(folder: Path, p, bars) -> dict[str, list[Path]]:
    folder.mkdir(parents=True, exist_ok=True)
    out, y = {}, None
    for date in pd.date_range(START, END, freq=f"{REFIT_MONTHS}MS"):
        name = f"{date:%Y-%m-%d}"
        out[name] = [folder / f"{name}_{s}.txt" for s in SEEDS]
        if not all(f.exists() for f in out[name]):
            y = labels(p, bars) if y is None else y
            old = training_rows(p, y, date)
            model = Trees().fit(p.x[old], y[old])
            for path, booster in zip(out[name], model.boosters, strict=True):
                booster.save_model(path)
    return out


def compare(p, bars, models, forecast) -> dict:
    """Every input, forecast and position of every decision, engine against research."""
    e, hours, done = Engine(bars.close.columns), bars.close.index, 0
    home = e.coins.get_indexer(p.coins)
    table, cost = p.table(forecast), pf.costs(p)
    first = p.times.searchsorted(pd.Timestamp(START))
    last = p.times.searchsorted(pd.Timestamp(END) + pd.Timedelta(days=1))
    held = np.zeros(len(p.coins))
    size = {"rows": 0, "inputs": 0, "inputs_off": 0}
    worst = {"input": 0.0, "forecast": 0.0, "position": 0.0}
    ends = np.searchsorted(p.time, np.arange(len(p.times) + 1))
    x, names = p.x.to_numpy(np.float32), list(p.x.columns)
    if names != e.columns:
        raise SystemExit("the engine and the research code order the inputs differently")
    dates = {pd.Timestamp(d): f for d, f in models.items()}
    for t in range(first, min(last, len(p.times))):
        now = p.times[t]
        if now in dates:
            e.load(dates[now])
        end = hours.get_loc(now) + 1
        part = {k: v if k == "funding" else v.iloc[done:end] for k, v in vars(bars).items()}
        e.push(Bars(**part))
        done = end
        coin, ours = e.inputs(with_model=True)
        rows = slice(ends[t], ends[t + 1])
        if not np.array_equal(coin, home[p.coin[rows]]):
            raise SystemExit(f"{now}: the engine trades other coins than the research code")
        theirs = x[rows]
        scale = np.maximum(np.abs(theirs), 1)
        with np.errstate(invalid="ignore"):
            off = np.abs(ours - theirs) / scale
        same = (ours == theirs) | (np.isnan(ours) & np.isnan(theirs))
        off = np.where(same, 0, np.where(np.isnan(off), np.inf, off))
        size["rows"] += len(coin)
        size["inputs"] += off.size
        size["inputs_off"] += int((off > 1e-5).sum())
        worst["input"] = max(worst["input"], off.max())
        gap = np.abs(e.state()["forecast"][home] - table[t])
        worst["forecast"] = max(worst["forecast"], np.nanmax(gap))
        wide = np.zeros(len(e.coins))
        wide[home] = held
        wanted = pf.optimal_positions(held, table[t], p, t, cost[t])
        worst["position"] = max(worst["position"], np.abs(e.decide(wide)[home] - wanted).max())
        held = wanted
    gaps = {f"worst_{k}": float(v) for k, v in worst.items()}
    return {"decisions": int(last - first)} | size | gaps


if __name__ == "__main__":
    source, folder, forecasts = map(Path, sys.argv[1:4])
    bars = load(source)
    p = panel(bars)
    models = fit_models(folder, p, bars)
    forecast = np.load(forecasts / f"trees_{START}.npy")
    report = compare(p, bars, models, forecast)
    print(report, flush=True)
    research = pf.backtest(forecast, p, bars, START, END)
    stop = research.index[-1] + pd.Timedelta(hours=4)
    del p
    rows = {"Python research code": research}
    for name, at_execution in (("C++ engine, sized at the trade price", True),
                               ("C++ engine, sized at the decision", False)):  # fmt: skip
        e, began = Engine(bars.close.columns), time.perf_counter()
        rows[name] = e.replay(bars, models, START, stop, at_execution)
        report["replay_seconds"] = round(time.perf_counter() - began, 1)
    report["worst_profit_gap"] = float(
        (rows["C++ engine, sized at the trade price"].net - research.net).abs().max()
    )
    report["replay_hours"], report["replay_coins"] = bars.close.shape
    table = pd.DataFrame({"run": k} | describe(v) for k, v in rows.items())
    table.round(3).to_csv(ROOT / "reports/ml_engine.csv", index=False)
    (ROOT / "reports/ml_engine.json").write_text(json.dumps(report, indent=1) + "\n")
    print(table.round(3).to_string(), json.dumps(report, indent=1), sep="\n")
