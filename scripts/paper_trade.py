"""Append today's signals to paper/signals.csv. Run after the US close by GitHub Actions.

Only the latest close is ever recorded. Missed days are not filled in later, so every row was
written before the returns it is judged on. No orders are placed.
"""

from datetime import UTC, datetime

import pandas as pd
import yfinance as yf

from regime_detection.experiment import ROOT
from regime_detection.paper import latest_signal
from regime_detection.transfer import TRADING_DAYS

FUNDS = (
    "SPY EWA EWC EWD EWG EWH EWI EWJ EWK EWL EWM EWN EWO EWP EWQ EWS EWT EWU EWW EWY EWZ"
).split()
LOG = ROOT / "paper/signals.csv"


def main() -> None:
    prices = yf.download([*FUNDS, "^IRX"], period="8y", auto_adjust=True, progress=False)["Close"]
    prices = prices[prices["SPY"].notna()]
    now = datetime.now(UTC)
    if prices.index[-1].date() == now.date() and now.hour < 21:
        prices = prices.iloc[:-1]  # today's session has not closed yet
    cash = (prices["^IRX"].ffill().bfill().shift(1) / 100 / TRADING_DAYS).iloc[1:]
    returns = prices[FUNDS].pct_change(fill_method=None).iloc[1:]
    today = returns.index[-1].date().isoformat()

    log = pd.read_csv(LOG) if LOG.exists() else pd.DataFrame(columns=["date"])
    if (log["date"] >= today).any():
        print(f"{today} is already recorded")
        return
    rows = []
    for fund in FUNDS:
        signal = latest_signal(returns[fund], cash, ROOT / "paper/model.json")
        if signal["date"] != today:
            print(f"{fund}: no price for {today}, skipped")
            continue
        rows.append({"recorded_at": now.isoformat(timespec="seconds"), "fund": fund, **signal})
    if not rows:
        raise SystemExit("no fund had a price for the latest day")
    pd.concat([log, pd.DataFrame(rows)] if len(log) else [pd.DataFrame(rows)]).to_csv(
        LOG, index=False
    )
    print(f"recorded {len(rows)} signals for {today}")


if __name__ == "__main__":
    main()
