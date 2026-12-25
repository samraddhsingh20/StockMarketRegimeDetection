"""After round 6: how close do other rules without an HMM come on the same six countries?"""

import pandas as pd
from momentum_emerging_test import COUNTRIES, country_factor

from regime_detection.backtest import sharpe
from regime_detection.experiment import ROOT, load_config
from regime_detection.momentum import (
    CHOSEN_CAP,
    controls,
    momentum_features,
    risk_weight,
    simulate,
    smooth,
)
from regime_detection.stats import bootstrap_sharpe_gap


def published(data: pd.DataFrame, cap: float = CHOSEN_CAP) -> dict[str, pd.Series]:
    """Simple versions of two published rules, using data up to each day's close."""
    vol = data["momentum"].rolling(126).std()
    market = (1 + data["market"]).cumprod()
    falling = market < market.shift(504).fillna(market.iloc[0])
    market_vol = data["market"].rolling(126).std()
    panic = falling & (market_vol > market_vol.expanding(252).median())
    return {
        "six-month volatility (Barroso and Santa-Clara)": (vol.expanding(252).mean() / vol).clip(
            upper=cap
        ),
        "out in falling, volatile markets (after Daniel and Moskowitz)": (~panic).astype(float),
    }


def main() -> None:
    stored = pd.read_csv(
        ROOT / "reports/momentum_daily_emerging.csv", index_col=0, parse_dates=True
    )
    ours, hold = stored["HMM"], stored["Unmanaged momentum"]
    books: dict[str, dict[str, pd.Series]] = {}
    for c in COUNTRIES:
        data = country_factor(c)
        size = risk_weight(data)
        rules = pd.DataFrame({**controls(momentum_features(data)), **published(data)})
        rules = rules.loc[pd.DataFrame(controls(momentum_features(data))).dropna().index]
        for name in rules:
            result = simulate(smooth(rules[name].dropna()), data["momentum"])["excess"]
            books.setdefault(name, {})[c] = result * size.loc[result.index]
    inf = load_config()["inference"]
    boot = (inf["bootstrap_reps"], inf["mean_block"], inf["seed"])
    rows = {}
    for name, parts in books.items():
        pooled = pd.DataFrame(parts).mean(axis=1).loc[ours.index]
        g = bootstrap_sharpe_gap(ours.to_numpy(), pooled.to_numpy(), *boot)
        rows[name] = {
            "sharpe": sharpe(pooled),
            "ratio": sharpe(pooled) / sharpe(hold),
            "hmm_minus_rule": g["gap"],
            "low": g["gap_low"],
            "high": g["gap_high"],
        }
    table = pd.DataFrame(rows).T
    table.round(4).to_csv(ROOT / "reports/momentum_simple_rules.csv", index_label="rule")
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
