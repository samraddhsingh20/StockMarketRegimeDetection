"""After round 7: results by period, and drawdowns, from the stored daily returns."""

import pandas as pd

from regime_detection.backtest import sharpe
from regime_detection.experiment import ROOT

HMM, HOLD = "HMM", "Unmanaged momentum"
PERIODS = {"1975-2024": (1975, 2024), "1975-1989": (1975, 1989), "1990-1999": (1990, 1999),
           "2000-2009": (2000, 2009), "2010-2024": (2010, 2024)}  # fmt: skip


def drawdown(excess: pd.Series) -> float:
    wealth = (1 + excess * 0.1 / (excess.std() * 252**0.5)).cumprod()  # scaled to 10% volatility
    return float((wealth / wealth.cummax() - 1).min())


def main() -> None:
    d = pd.read_csv(ROOT / "reports/momentum_daily_commodity.csv", index_col=0, parse_dates=True)
    rows = {}
    for name, (first, last) in PERIODS.items():
        x = d[(d.index.year >= first) & (d.index.year <= last)]
        rows[name] = {"hmm": sharpe(x[HMM]), "unmanaged": sharpe(x[HOLD]),
                      "trend and volatility rule": sharpe(x["market trend + volatility scaling"]),
                      "hmm_drawdown_at_10pct_vol": drawdown(x[HMM]),
                      "unmanaged_drawdown_at_10pct_vol": drawdown(x[HOLD])}  # fmt: skip
    table = pd.DataFrame(rows).T
    table.round(4).to_csv(ROOT / "reports/momentum_commodity_periods.csv", index_label="period")
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
