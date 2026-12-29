"""Round 8 development, on data up to 1999 only. Every version tried is listed in the output.

Usage: python scripts/futures_develop.py path/to/pysystemtrade/data/futures
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from build_futures import CLASS, load

from regime_detection.backtest import sharpe
from regime_detection.experiment import ROOT
from regime_detection.futures import (
    LAG,
    TrendHMM,
    backtest,
    baum_welch,
    carry_signal,
    daily_vol,
    scaled_returns,
)

START = "1980"


def main() -> None:
    data = load(Path(sys.argv[1]), "1999-12-31")
    a = data["adjusted"]
    vol = daily_vol(a)
    z, live = scaled_returns(a, vol), vol.notna()
    group = pd.Series(CLASS)[a.columns]
    rows = {}

    def norm(f: pd.DataFrame) -> pd.DataFrame:
        return (f / f.stack().abs().mean()).clip(-2, 2).where(live)

    def relative(f: pd.DataFrame) -> pd.DataFrame:
        return f - f.T.groupby(group).transform("mean").T

    def test(name: str, forecast: pd.DataFrame, buffer: float = 0.3) -> None:
        b = backtest(forecast, data, CLASS, buffer=buffer).loc[START:]
        rows[name] = {"gross": sharpe(b["gross"]), "net": sharpe(b["net"]),
                      "net_1980s": sharpe(b["net"][:"1989"]),
                      "net_1990s": sharpe(b["net"]["1990":]),
                      "traded_per_year": b["traded"].mean() * 252}  # fmt: skip
        print(name, {k: round(v, 2) for k, v in rows[name].items()}, flush=True)

    def regimes(clip: float, k: int, step: int, mirrored: bool, free: bool) -> pd.DataFrame:
        """Fitted once on 1975-1989. `step` 5 uses weekly returns."""
        x = z.clip(-clip, clip).rolling(step, min_periods=step).sum() / step**0.5
        train = x.loc["1975":"1989"].iloc[::step].to_numpy()
        train = np.hstack([train, -train]) if mirrored else train
        move = (0.01 if k == 2 else 0.005) * step
        transition = np.full((k, k), move) + np.eye(k) * (1 - k * move)
        mean = np.linspace(-0.07, 0.07, k) * step**0.5
        var = np.linspace(0.9, 1.1, k) if free else np.ones(k)
        start = TrendHMM(np.full(k, 1 / k), transition, mean, var)
        model = baum_welch(train, start, 40, free)
        if step == 1:
            return norm(pd.DataFrame(model.expected_mean(x.to_numpy()), a.index, a.columns))
        out = np.full(x.shape, np.nan)
        for offset in range(step):
            rows_ = np.arange(offset, len(x), step)
            out[rows_] = model.filter(x.to_numpy()[rows_])[0] @ model.transition @ model.mean
        return norm(pd.DataFrame(out, a.index, a.columns))

    test("long only", live.astype(float).where(live))
    for n in (65, 125, 200, 250):
        test(f"trend, {n} days", np.sign(a - a.shift(n)).where(live))
    test("above or below 200-day average",
         np.sign(a - a.rolling(200, min_periods=200).mean()).where(live))  # fmt: skip
    for k in (32, 64):
        cross = (a.ewm(span=k).mean() - a.ewm(span=4 * k).mean()) / vol
        test(f"moving average crossover, {k} and {4 * k} days", norm(cross))
    carry = norm(carry_signal(data, vol))
    test("carry", carry)
    test("carry within each class", norm(relative(carry_signal(data, vol))))

    for k in (2, 3):
        for free in (False, True):
            test(f"{k} regimes, clip 5, free variance {free}", regimes(5, k, 1, False, free))
        for clip in (1.5, 2, 3):
            test(f"{k} regimes, clip {clip}", regimes(clip, k, 1, False, False))
        test(f"{k} regimes, weekly", regimes(3, k, 5, False, False))
    mirrored = {}
    for clip in (1, 1.5, 2, 2.5):
        for k in (2, 3):
            mirrored[clip, k] = regimes(clip, k, 1, True, False)
            test(f"{k} mirrored regimes, clip {clip}", mirrored[clip, k])
    for buffer in (0.2, 0.4, 0.6):
        test(f"2 mirrored regimes, clip 1.5, buffer {buffer}", mirrored[1.5, 2], buffer)
    smooth = {k: norm(mirrored[1.5, k].ewm(span=5).mean()) for k in (2, 3)}
    for span in (5, 10, 21):
        test(f"2 mirrored regimes, clip 1.5, smoothed {span}",
             norm(mirrored[1.5, 2].ewm(span=span).mean()))  # fmt: skip

    trend = np.sign(a - a.shift(250)).where(live)
    total = z.clip(-5, 5).fillna(0).cumsum()
    strength = norm(relative((total - total.shift(250)).where(live)))
    old_enough = live & live.shift(1250, fill_value=False)
    value = norm((total.shift(1250) - total.shift(250)).where(old_enough))
    skew = -z.clip(-6, 6).rolling(250, min_periods=200).skew().clip(-2, 2)
    skew, skew_within = norm(skew), norm(relative(skew))
    test("strength within each class", strength)
    test("five-year reversal", value)
    test("negative skew", skew)
    test("negative skew within each class", skew_within)
    for (clip, k), f in mirrored.items():
        if clip <= 2:
            test(f"{k} mirrored regimes, clip {clip}, smoothed 10, plus carry",
                 norm(norm(f.ewm(span=10).mean()) + carry))  # fmt: skip
    r = smooth[2]
    mixes = {
        "trend + carry": trend + carry,
        "regimes + carry": r + carry,
        "3 regimes + carry": smooth[3] + carry,
        "regimes + trend + 2 carry": r + trend + 2 * carry,
        "2 regimes + carry (double weight on regimes)": 2 * r + carry,
        "regimes + carry + skew": r + carry + skew,
        "regimes + carry + half skew": r + carry + 0.5 * skew,
        "regimes + carry + skew within class": r + carry + skew_within,
        "regimes + carry + strength within class": r + carry + strength,
        "trend + carry + skew": trend + carry + skew,
    }
    for name, f in mixes.items():
        test(name, norm(f))
    for name in ("regimes + carry", "regimes + carry + skew", "trend"):
        f = norm(mixes.get(name, trend))
        book = backtest(f, data, CLASS)["gross"]
        for span in (60, 125):
            size = (1 / book.ewm(span=span, min_periods=60).std()).shift(LAG)
            test(f"{name}, portfolio volatility held level over {span} days",
                 norm(f).mul(size / size.median(), axis=0))  # fmt: skip

    table = pd.DataFrame(rows).T
    table.round(4).to_csv(ROOT / "reports/futures_versions.csv", index_label="version")
    print(len(table), "versions")


if __name__ == "__main__":
    main()
