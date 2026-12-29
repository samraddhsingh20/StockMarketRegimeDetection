"""Draw the growth of the machine learning strategy from reports/ml_second_look_daily.csv."""

import make_figures as style
import matplotlib.pyplot as plt
import pandas as pd

if __name__ == "__main__":
    daily = pd.read_csv(style.REPORTS / "ml_second_look_daily.csv", index_col=0, parse_dates=True)
    fig, ax = plt.subplots(figsize=(10, 4.6), layout="constrained")
    lines = {"Boosted trees": (style.BLUE, "Boosted trees"),
             "Boosted trees, no optimiser": (style.ORANGE, "Same forecasts, fixed trading speed"),
             "Linear model": (style.MUTED, "Linear model")}  # fmt: skip
    for name, (color, label) in lines.items():
        total = daily[name].cumsum() * 100
        ax.plot(total, color=color, lw=2, label=label)
        ax.annotate(f"{total.iloc[-1]:+.0f}%", (total.index[-1], total.iloc[-1]), (6, 0),
                    textcoords="offset points", va="center", color=style.INK)  # fmt: skip
    ax.axhline(0, color=style.GRID, lw=1)
    ax.grid(axis="y")
    ax.set_ylabel("Profit, % of capital")
    ax.set_title("Profit after strict costs, 2024 to 2026 (a second look, not a clean test)",
                 loc="left", color=style.INK)  # fmt: skip
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(style.REPORTS / "ml_growth.png", dpi=160)
