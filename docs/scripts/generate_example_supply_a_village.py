"""Draw the figure of the example "Can it supply the village?"."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def draw_ten_years(ax):
    """The test, then the drawdown at two flows for ten years."""
    field = pd.DataFrame(
        {
            "time": [1, 3, 10, 30, 100, 300, 1000, 2880],
            "drawdown": [3.1, 3.5, 3.9, 4.3, 4.7, 5.1, 5.5, 5.9],
        }
    )
    test = wx.PumpingTest().fit(field, pumping_rate=6)
    flow = test.long_term_yield(available_drawdown=7, years=10)
    years = np.geomspace(1 / 525600, 10, 80)
    # A small drawdown keeps the yields under the flow of the test.
    fall = 6 / np.array(
        [test.long_term_yield(1, years=t) for t in years]
    )
    days = years * 365.25
    ax.plot(days, fall, color="#f47230", label="6 m3/h, as the test")
    ax.plot(
        days,
        fall * flow / 6,
        color="#15458f",
        label=f"{flow:.1f} m3/h, the long-term yield",
    )
    ax.plot(
        field["time"] / 1440,
        field["drawdown"],
        "o",
        color="black",
        label="Measured",
    )
    ax.axhline(7, color="0.4", linestyle="--", label="Pump")
    ax.set_xscale("log")
    ax.set_xticks(
        [1 / 1440, 1 / 24, 1, 30, 365, 3652],
        ["1 min", "1 h", "1 day", "1 month", "1 year", "10 years"],
    )
    ax.minorticks_off()
    ax.set_ylim(8.2, 0)
    ax.set_ylabel("Drawdown (m)")
    ax.grid(color="0.9")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Ten years of pumping", loc="left")
    ax.legend(frameon=False, loc="upper right")


def make_supply():
    """Quantity beside quality."""
    lab = pd.DataFrame(
        {
            "site": ["Village"],
            "Ca": [30],
            "Mg": [9],
            "Na": [38],
            "K": [3],
            "HCO3": [205],
            "Cl": [14],
            "SO4": [9],
            "NO3": [6],
            "F": [2.1],
            "Fe": [0.1],
            "E. coli": [0],
        }
    )
    figure, axes = plt.subplots(
        1, 2, figsize=(13.5, 5), layout="constrained"
    )
    draw_ten_years(axes[0])
    wx.WaterQuality().fit(lab).plot("limits", ax=axes[1])
    save(figure, "examples/village_supply.png")


if __name__ == "__main__":
    make_supply()
