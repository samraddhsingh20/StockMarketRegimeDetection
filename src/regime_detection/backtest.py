"""Vectorised pandas backtester for a single risky asset against cash."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import TRADING_DAYS


def run_backtest(
    target: pd.Series,
    asset: pd.Series,
    cash: pd.Series,
    execution_lag: int = 1,
    cost_bps: float = 5.0,
) -> pd.DataFrame:
    """Turn target weights, decided at each close, into net daily returns.

    A target from close t earns the return of day t + execution_lag. Turnover is the change in
    held weight; the first purchase is charged too. Simple returns are used because they, unlike
    log returns, add up across holdings. Weights are restored daily, and the small cost of doing so
    is ignored (it is exactly zero for weights of 0 or 1).
    """
    if execution_lag < 1:
        raise ValueError("execution_lag must be at least 1: lag 0 trades on the return it predicts")
    if not target.index.equals(asset.index) or not target.index.equals(cash.index):
        raise ValueError("target, asset and cash must share one index")
    position = target.shift(execution_lag).fillna(0.0)
    turnover = position.diff().abs().fillna(position.abs())
    cost = turnover * cost_bps / 1e4
    net = position * asset + (1 - position) * cash - cost
    return pd.DataFrame(
        {"position": position, "turnover": turnover, "cost": cost, "net": net, "excess": net - cash}
    )


def sharpe(excess: pd.Series | np.ndarray) -> float:
    """Annualised Sharpe ratio of daily excess returns."""
    x = np.asarray(excess)
    sd = x.std(ddof=1)
    return float(x.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else float("nan")


def max_drawdown(net: pd.Series) -> float:
    wealth = np.concatenate([[1.0], (1 + net).cumprod().to_numpy()])
    return float((wealth / np.maximum.accumulate(wealth) - 1).min())


def summarise(result: pd.DataFrame) -> dict[str, float]:
    years = len(result) / TRADING_DAYS
    return {
        "sharpe": sharpe(result["excess"]),
        "cagr": float((1 + result["net"]).prod() ** (1 / years) - 1),
        "volatility": float(result["net"].std() * np.sqrt(TRADING_DAYS)),
        "max_drawdown": max_drawdown(result["net"]),
        "exposure": float(result["position"].mean()),
        "turnover_per_year": float(result["turnover"].sum() / years),
    }
