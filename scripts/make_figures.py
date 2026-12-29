"""Draw the README figures from the files in reports/."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from regime_detection.experiment import ROOT

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID, SHADE = "#191919", "#666666", "#e7e7e7", "#dcdcdc"
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": INK,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
    }
)
REPORTS = ROOT / "reports"
SERIES = {"HMM regime strategy": BLUE, "Buy and hold": ORANGE}


def wealth_and_drawdown() -> None:
    daily = pd.read_csv(REPORTS / "daily.csv", index_col=0, parse_dates=True)
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(10, 6.6), sharex=True, height_ratios=[2, 1], layout="constrained"
    )
    for name, color in SERIES.items():
        wealth = (1 + daily[name]).cumprod()
        top.plot(wealth, color=color, lw=1.6, label=name)
        bottom.plot((wealth / wealth.cummax().clip(lower=1) - 1) * 100, color=color, lw=1.2)
    for ax in (top, bottom):
        out = (daily["position"] == 0).to_numpy()
        ax.fill_between(
            daily.index, 0, 1, where=out, step="mid", color=SHADE, lw=0, zorder=0,
            transform=ax.get_xaxis_transform(), label="Strategy in T-bills",
        )
        ax.axvline(pd.Timestamp("2024-01-01"), color=MUTED, lw=1, ls=":")
        ax.grid(axis="y")
        ax.margins(x=0.01)
    top.text(pd.Timestamp("2024-02-15"), 0.62, "holdout", color=MUTED, fontsize=9)
    top.set_yscale("log")
    top.set_yticks([0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
    top.minorticks_off()
    top.set_ylabel("Growth of $1, net (log scale)")
    bottom.set_ylabel("Drawdown (%)")
    top.legend(loc="upper left", frameon=False)
    top.set_title("Similar risk-adjusted return, much smaller drawdowns", loc="left", weight="bold")
    fig.savefig(REPORTS / "wealth_drawdown.png", dpi=150)


def sensitivity() -> None:
    table = pd.read_csv(REPORTS / "sensitivity.csv", index_col=0)
    column = "Full walk-forward (2000 on): ratio"
    y = np.arange(len(table))[::-1]
    fig, ax = plt.subplots(figsize=(10, 4.6), layout="constrained")
    ax.hlines(y, 1, table[column], color=GRID, lw=2)
    ax.scatter(table[column], y, s=60, color=BLUE, zorder=3)
    for value, row in zip(table[column], y, strict=True):
        left = value < 1
        ax.annotate(
            f"{value:.2f}x", (value, row), (-9 if left else 9, 0), textcoords="offset points",
            va="center", ha="right" if left else "left",
        )
    for x, label in ((1.0, "same as buy and hold"), (1.5, "claimed lift, 1.5x")):
        ax.axvline(x, color=MUTED, lw=1, ls="-" if x == 1 else "--", zorder=1)
        ax.text(x + 0.005, len(table) - 0.35, label, color=MUTED, fontsize=9)
    ax.set_yticks(y, table.index)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set_xlim(0.9, 1.65)
    ax.set_ylim(-0.6, len(table) + 0.1)
    ax.set_xlabel("Sharpe ratio relative to buy and hold, 2000 to September 2026")
    ax.set_title("No SPY setting reaches 1.5x", loc="left", weight="bold")
    fig.savefig(REPORTS / "sensitivity.png", dpi=150)


def futures_growth() -> None:
    daily = pd.read_csv(REPORTS / "futures_daily.csv", index_col=0, parse_dates=True)
    fig, ax = plt.subplots(figsize=(10, 4.4), layout="constrained")
    names = {
        "Regimes + carry": (BLUE, 2.0),
        "Simple trend rule": (ORANGE, 1.4),
        "Buy and hold S&P 500": (MUTED, 1.4),
    }
    for name, (color, width) in names.items():
        # Same volatility for all, so the gap shows the difference in Sharpe ratio.
        wealth = (1 + daily[name] * 0.1 / (daily[name].std() * np.sqrt(252))).cumprod()
        ax.plot(wealth, color=color, lw=width, label=f"{name}: ${wealth.iloc[-1]:.1f}")
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 5, 10], ["$1", "$2", "$5", "$10"])
    ax.minorticks_off()
    ax.grid(axis="y")
    ax.legend(frameon=False, loc="upper left")
    ax.set_title(
        "Growth of $1 above cash after costs, 2000 to March 2024, all scaled to 10% volatility",
        loc="left",
        fontsize=11,
    )
    fig.savefig(REPORTS / "futures_growth.png", dpi=150)


def momentum_growth() -> None:
    daily = pd.read_csv(REPORTS / "momentum_daily_emerging.csv", index_col=0, parse_dates=True)
    fig, ax = plt.subplots(figsize=(10, 4.2), layout="constrained")
    names = {"HMM": (BLUE, "Momentum by regime"), "Unmanaged momentum": (ORANGE, "Unmanaged")}
    for name, (color, label) in names.items():
        # Same volatility for both, so the gap shows the difference in Sharpe ratio.
        wealth = (1 + daily[name] * 0.1 / (daily[name].std() * np.sqrt(252))).cumprod()
        ax.plot(wealth, color=color, lw=1.6, label=label)
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 5, 10, 20, 40], [f"${v}" for v in (1, 2, 5, 10, 20, 40)])
    ax.minorticks_off()
    ax.grid(axis="y")
    ax.legend(frameon=False, loc="upper left")
    ax.set_title(
        "Growth of $1 above cash, six emerging markets, both scaled to 10% volatility",
        loc="left",
        fontsize=11,
    )
    fig.savefig(REPORTS / "momentum_growth.png", dpi=150)


if __name__ == "__main__":
    wealth_and_drawdown()
    sensitivity()
    momentum_growth()
    futures_growth()
