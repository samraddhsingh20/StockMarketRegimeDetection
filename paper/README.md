# Paper-trading record

Every trading day after the US close, `scripts/paper_trade.py` records what the frozen model
(`model.json`, trained on US data to 30 October 2026) would hold in SPY and 20 country funds. A target of 1 means hold the
fund and 0 means hold T-bills. A target is traded at the next close.

- **No orders are placed and no money is involved.**
- Rows are only ever added for the latest close. The Git history shows when each was written.
- The model will not be refitted or changed. A few weeks of rows say almost nothing about a Sharpe ratio.
