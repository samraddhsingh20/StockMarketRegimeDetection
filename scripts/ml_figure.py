"""Draw the growth of the machine learning strategies from their daily profits in reports/."""

import make_figures as style
import matplotlib.pyplot as plt
import pandas as pd

if __name__ == "__main__":
    def read(name):
        return pd.read_csv(style.REPORTS / name, index_col=0, parse_dates=True)

    daily = read("ml_second_look_daily.csv").rename(columns={"Boosted trees": "second"})
    daily["third"] = read("ml_hourly_daily.csv")["net"]
    fig, ax = plt.subplots(figsize=(10, 4.6), layout="constrained")
    lines = {"third": (style.BLUE, "Third version, every hour"),
             "second": (style.ORANGE, "Second version, every four hours"),
             "Linear model": (style.MUTED, "Linear model")}  # fmt: skip
    for name, (color, label) in lines.items():
        total = daily[name].cumsum() * 100
        ax.plot(total, color=color, lw=2, label=label)
        ax.annotate(f"{total.iloc[-1]:+.0f}%", (total.index[-1], total.iloc[-1]), (6, 0),
                    textcoords="offset points", va="center", color=style.INK)  # fmt: skip
    ax.axhline(0, color=style.GRID, lw=1)
    ax.grid(axis="y")
    ax.set_ylabel("Profit, % of capital")
    ax.set_title("Profit after strict costs, 2024 to 2026 (not a clean test)",
                 loc="left", color=style.INK)  # fmt: skip
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(style.REPORTS / "ml_growth.png", dpi=160)
