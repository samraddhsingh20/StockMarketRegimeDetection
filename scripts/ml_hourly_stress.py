"""Try to break the hourly version's 2024 to 2026 result. Nothing is chosen from what this shows.

Usage: python scripts/ml_hourly_stress.py BARS_DIR DATA_DIR MODELS_DIR [PLACEBOS]

The questions of `ml_stress.py`, and one more: does the profit need trades right after the decision?
BARS_DIR holds the 15-minute bars, to fill orders in other parts of the hour.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from ml_build import load
from ml_stress import (
    CAPITAL,
    END,
    START,
    YEAR,
    best_of,
    coin_returns,
    deflated,
    factor_days,
    newey_west,  # fmt: skip
    same_spread,
    shuffled,
    skill,
)
from ml_test import kept

from crypto_ml import hourly
from crypto_ml import portfolio as pf
from crypto_ml.features import panel
from crypto_ml.model import labels
from regime_detection.experiment import ROOT

ALL_VERSIONS, SAME_YEARS = 1630, 14
QUARTER = pd.Timedelta(minutes=15)


def quarters(path: Path) -> tuple[str, pd.DataFrame]:
    """Average prices inside each hour, labelled with the decision just before that hour."""
    b = pd.read_parquet(path)
    b.index = b.pop("date").dt.tz_localize(None)
    b = b[~b.index.duplicated()]
    price, hour = (b["open"] + b["high"] + b["low"] + b["close"]) / 4, b.index.floor("h")
    part = (b.index - hour) // QUARTER
    each = price.groupby([hour, part]).first().unstack().reindex(columns=range(4))
    return path.name.split("_USDT")[0], pd.DataFrame({
        "first 15 minutes": each[0], "four quarters of the hour": each.mean(axis=1, skipna=False),
        "last 45 minutes": each[[1, 2, 3]].mean(axis=1, skipna=False),
        "last 15 minutes": each[3]})  # fmt: skip


def fills(folder: Path, bars) -> dict[str, pd.DataFrame]:
    files = [f for f in sorted(folder.glob("*.parquet"))
             if f.name.split("_USDT")[0] in bars.close.columns]  # fmt: skip
    with ProcessPoolExecutor(4) as pool:
        coins = dict(pool.map(quarters, files, chunksize=16))
    names = next(iter(coins.values())).columns
    tables = {n: pd.DataFrame({c: t[n] for c, t in coins.items()}) for n in names}
    return {n: t.reindex_like(bars.close) for n, t in tables.items()}


def known_factors(data: Path) -> pd.DataFrame:
    bars = load(data)
    p = panel(bars)
    return factor_days(p, coin_returns(p, bars))


if __name__ == "__main__":
    folder, placebos = Path(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 2
    stop = pd.Timestamp(END) + pd.Timedelta(days=1)
    with ProcessPoolExecutor(1) as pool:  # its memory is given back when it ends
        factors = pool.submit(known_factors, Path(sys.argv[2])).result()
    bars = load(Path(sys.argv[2])).between(None, stop + pd.Timedelta(hours=1))
    p = hourly.collect(bars)
    forecast = np.load(folder / f"forecast_{START}.npy")
    report = json.loads((ROOT / "reports/ml_hourly.json").read_text())
    base = pf.by_day(hourly.backtest(forecast, p, bars, START, stop))

    def row(b: pd.DataFrame) -> dict:
        d = pf.by_day(b)
        return {"sharpe": pf.sharpe(d.net), "return_pct": d.net.mean() * YEAR * 100,
                "cost_pct": d.cost.mean() * YEAR * 100}  # fmt: skip

    rows = []
    for name, price in fills(Path(sys.argv[1]), bars).items():
        rows.append({"filled in": name} | row(hourly.backtest(forecast, p, bars, START, stop,
                                                              price=price)))  # fmt: skip
        print(rows[-1], flush=True)
    pd.DataFrame(rows).round(3).to_csv(ROOT / "reports/ml_hourly_fills.csv", index=False)

    rows = [{"capital": 0} | row(hourly.backtest(forecast, p, bars, START, stop))]
    for capital in CAPITAL:
        impact = pf.impact_table(p, capital)
        b = hourly.backtest(forecast, p, bars, START, stop, impact=impact)
        rows.append({"capital": capital} | row(b))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).round(3).to_csv(ROOT / "reports/ml_hourly_capacity.csv", index=False)

    net = base.net.to_numpy()
    for name, trials in (("all_versions", ALL_VERSIONS), ("same_years", SAME_YEARS)):
        report[f"trials_{name}"] = trials
        report[f"luck_sharpe_{name}"] = round(best_of(trials, len(net)), 3)
        report[f"chance_real_{name}"] = round(deflated(net, trials), 4)
    factors = factors.reindex(base.index)
    x = np.column_stack([np.ones(len(net)), factors.to_numpy()])
    b, t = newey_west(net, x)
    report |= {"alpha_pct": round(b[0] * YEAR * 100, 1), "alpha_t": round(t[0], 2),
               "r2": round(1 - (net - x @ b).var() / net.var(), 3),
               "factor_t": dict(zip(factors, t[1:].round(1), strict=True))}  # fmt: skip
    outcomes = {h: labels(p, bars, h) for h in hourly.HORIZONS}
    for h, y in outcomes.items():
        ic = skill(p, forecast, y).resample("D").mean().dropna()
        _, t = newey_west(ic.to_numpy(), np.ones((len(ic), 1)))
        report |= {f"rank_correlation_{h}h": round(ic.mean(), 4),
                   f"rank_correlation_{h}h_t": round(t[0], 1)}  # fmt: skip
    print(json.dumps(report, indent=1), flush=True)
    (ROOT / "reports/ml_hourly.json").write_text(json.dumps(report, indent=1) + "\n")

    rows, hourly.SEEDS = [], (1,)
    for seed in range(1, placebos + 1):
        noise = {h: shuffled(p, y, seed) for h, y in outcomes.items()}
        hourly.labels = lambda p, bars, h, z=noise: z[h]
        where = folder / f"placebo_{seed}"
        fake = kept(folder, f"placebo_{seed}",
                    lambda w=where: hourly.walk_forward(p, bars, START, END, w)[0])  # fmt: skip
        d = pf.by_day(hourly.backtest(same_spread(p, fake, forecast), p, bars, START, stop))
        rows.append({"placebo": seed, "rank_correlation_8h": skill(p, fake, outcomes[8]).mean(),
                     "sharpe": pf.sharpe(d.net), "sharpe_before_costs": pf.sharpe(d.net + d.cost),
                     "return_pct": d.net.mean() * YEAR * 100})  # fmt: skip
        print(rows[-1], flush=True)
    pd.DataFrame(rows).round(4).to_csv(ROOT / "reports/ml_hourly_placebo.csv", index=False)
