"""Try to break the second version's 2024 to 2026 result. Nothing is chosen from what this shows.

Usage: python scripts/ml_stress.py DATA_DIR FORECASTS_DIR [PLACEBOS]

1. Capacity: profit after a square-root law of market impact, by the money traded.
2. Luck: how good the best of many worthless strategies would look (the deflated Sharpe ratio).
3. Known factors: what is left after momentum, reversal, funding, volatility and size.
4. Placebo: the same pipeline, trained on labels shuffled between the coins of each hour.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from ml_build import load
from ml_test import kept
from scipy.stats import kurtosis, norm, skew

from crypto_ml import portfolio as pf
from crypto_ml.features import Panel, panel
from crypto_ml.model import Trees, execution_price, funding_paid, labels, walk_forward
from regime_detection.experiment import ROOT

START, END = "2024-01-01", "2026-12-25"
CAPITAL = (1e6, 3e6, 1e7, 3e7, 1e8)
ALL_VERSIONS = 1570  # everything ever tried in this repository
SAME_YEARS = 13  # looks at 2024 to 2026: twelve single-shot tests, then this second look
FACTORS = {"momentum": "return_720h_rank", "reversal": "return_24h_rank",
           "funding": "funding_7d_rank", "volatility": "vol_month_rank",
           "size": "size_rank"}  # fmt: skip
LAGS = 10  # days, for standard errors that allow for slow swings
YEAR = 365


def newey_west(y: np.ndarray, x: np.ndarray, lags: int = LAGS) -> tuple[np.ndarray, np.ndarray]:
    """Least squares, with t-values that allow for errors related over time."""
    inverse = np.linalg.inv(x.T @ x)
    b = inverse @ x.T @ y
    e = x * (y - x @ b)[:, None]
    middle = e.T @ e
    for k in range(1, lags + 1):
        cross = e[k:].T @ e[:-k]
        middle += (1 - k / (lags + 1)) * (cross + cross.T)
    return b, b / np.sqrt(np.diag(inverse @ middle @ inverse))


def best_of(trials: int, days: int) -> float:
    """Yearly Sharpe expected from the best of `trials` strategies that are worth nothing."""
    e = 0.5772156649
    top = (1 - e) * norm.ppf(1 - 1 / trials) + e * norm.ppf(1 - 1 / (trials * np.e))
    return float(top * np.sqrt(YEAR / days))


def deflated(daily: np.ndarray, trials: int) -> float:
    """Chance that the true Sharpe beats that best-of-many, given fat tails (Bailey and Lopez de
    Prado, 2014). The spread between trials is taken from the null, one over the days."""
    s, hurdle = daily.mean() / daily.std(), best_of(trials, len(daily)) / np.sqrt(YEAR)
    spread = 1 - skew(daily) * s + (kurtosis(daily, fisher=False) - 1) / 4 * s**2
    return float(norm.cdf((s - hurdle) * np.sqrt((len(daily) - 1) / spread)))


def coin_returns(p: Panel, bars) -> np.ndarray:
    """What a long earns from each decision to the next, after funding and before costs."""
    price = execution_price(bars)[p.coins].reindex(p.times).to_numpy()
    out = np.full(price.shape, np.nan)
    out[:-1] = price[1:] / price[:-1] - 1
    return out - funding_paid(p, bars)


def factor_days(p: Panel, returns: np.ndarray) -> pd.DataFrame:
    """Daily profit of $1 of longs plus shorts in each factor, without any costs."""
    out = {}
    held = np.where(p.tradable & np.isfinite(returns), 1.0, np.nan)
    known = np.nan_to_num(returns)
    out["market"] = np.nansum(held * known, 1) / np.maximum(np.nansum(held, 1), 1)
    for name, column in FACTORS.items():
        w = p.table(p.x[column].to_numpy("float64")) * held
        w -= np.nanmean(np.where(np.isfinite(w), w, np.nan), axis=1, keepdims=True)
        out[name] = np.nansum(w * known, 1) / np.nansum(np.abs(w), 1)
    return pd.DataFrame(out, p.times).loc[START:END].resample("D").sum()


def skill(p: Panel, forecast: np.ndarray, y: np.ndarray) -> pd.Series:
    """Rank correlation of forecast and outcome between the coins of each decision."""
    ok = np.isfinite(forecast) & np.isfinite(y)
    d = pd.DataFrame({"t": p.time[ok], "f": forecast[ok], "y": y[ok]})
    r = d.groupby("t")[["f", "y"]].rank()
    r["t"] = d["t"]
    c = r - r.groupby("t").transform("mean").assign(t=0)
    g = pd.DataFrame({"fy": c.f * c.y, "ff": c.f**2, "yy": c.y**2}).groupby(d["t"]).sum()
    return pd.Series((g.fy / np.sqrt(g.ff * g.yy)).to_numpy(), p.times[g.index])


def shuffled(p: Panel, y: np.ndarray, seed: int) -> np.ndarray:
    """Each hour's labels, dealt out again at random between its coins."""
    order = np.lexsort((np.random.default_rng(seed).random(len(y)), p.time))
    return y[order]


def same_spread(p: Panel, forecast: np.ndarray, like: np.ndarray) -> np.ndarray:
    """Stretch each hour's forecasts to the spread of the real ones, so that they are traded."""
    f, g = pd.Series(forecast).groupby(p.time), pd.Series(like).groupby(p.time)
    return ((forecast - f.transform("mean")) / f.transform("std") * g.transform("std")).to_numpy()


if __name__ == "__main__":
    folder, placebos = Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 5
    bars = load(Path(sys.argv[1]))
    p = panel(bars)
    y = labels(p, bars)
    forecast = np.load(folder / f"trees_{START}.npy")
    base = pf.by_day(pf.backtest(forecast, p, bars, START, END))
    report = {}

    rows = []
    for capital in (0, *CAPITAL):
        impact = pf.impact_table(p, capital) if capital else None
        d = pf.by_day(pf.backtest(forecast, p, bars, START, END, impact=impact))
        rows.append({"capital": capital, "sharpe": pf.sharpe(d.net),
                     "return_pct": d.net.mean() * YEAR * 100,
                     "cost_pct": d.cost.mean() * YEAR * 100,
                     "profit_a_year": d.net.mean() * YEAR * capital})  # fmt: skip
    capacity = pd.DataFrame(rows)
    capacity.round(3).to_csv(ROOT / "reports/ml_capacity.csv", index=False)
    print(capacity.round(2).to_string(), flush=True)

    net = base.net.to_numpy()
    for name, trials in (("all_versions", ALL_VERSIONS), ("same_years", SAME_YEARS)):
        report[f"trials_{name}"] = trials
        report[f"luck_sharpe_{name}"] = round(best_of(trials, len(net)), 3)
        report[f"chance_real_{name}"] = round(deflated(net, trials), 4)

    returns = coin_returns(p, bars)
    factors = factor_days(p, returns).reindex(base.index)
    x = np.column_stack([np.ones(len(net)), factors.to_numpy()])
    rows = []
    for name, series in (("after costs", net), ("before costs", net + base.cost.to_numpy())):
        b, t = newey_west(series, x)
        left = series - x @ b
        rows.append({"profit": name, "alpha_pct": b[0] * YEAR * 100, "alpha_t": t[0],
                     "r2": 1 - left.var() / series.var(),
                     "sharpe_left": (b[0] + left).mean() / left.std() * np.sqrt(YEAR)}
                    | {f"beta_{k}": v for k, v in zip(factors, b[1:], strict=True)}
                    | {f"t_{k}": v for k, v in zip(factors, t[1:], strict=True)})  # fmt: skip
    table = pd.DataFrame(rows)
    table.round(3).to_csv(ROOT / "reports/ml_factors.csv", index=False)
    print(table.round(3).T.to_string(), flush=True)
    report["factor_sharpes"] = {k: round(pf.sharpe(v), 2) for k, v in factors.items()}

    ic = skill(p, forecast, y).resample("D").mean().dropna()
    _, t = newey_west(ic.to_numpy(), np.ones((len(ic), 1)))
    report |= {"rank_correlation": round(ic.mean(), 4), "rank_correlation_t": round(t[0], 1),
               "rank_correlation_days_pct": round((ic > 0).mean() * 100, 1)}  # fmt: skip
    print(json.dumps(report, indent=1), flush=True)

    rows = []
    for seed in range(1, placebos + 1):
        noise = shuffled(p, y, seed)
        fake = kept(
            folder, f"placebo_{seed}", lambda z=noise: walk_forward(p, z, START, END, Trees)
        )
        d = pf.by_day(pf.backtest(same_spread(p, fake, forecast), p, bars, START, END))
        rows.append({"placebo": seed, "rank_correlation": skill(p, fake, y).mean(),
                     "sharpe": pf.sharpe(d.net), "sharpe_before_costs": pf.sharpe(d.net + d.cost),
                     "return_pct": d.net.mean() * YEAR * 100})  # fmt: skip
        print(rows[-1], flush=True)
    pd.DataFrame(rows).round(4).to_csv(ROOT / "reports/ml_placebo.csv", index=False)
    (ROOT / "reports/ml_stress.json").write_text(json.dumps(report, indent=1) + "\n")
