"""Draw the figure of the page about water quality."""

from pathlib import Path

import matplotlib.pyplot as plt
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


def make_piper_and_limits():
    """A Piper diagram beside the values divided by their limits."""
    lab = pd.DataFrame(
        {
            "site": ["F1", "F2", "F3", "F4"],
            "Ca": [48, 60, 9, 75],
            "Mg": [12, 18, 4, 20],
            "Na": [14, 45, 110, 30],
            "K": [2, 6, 3, 4],
            "HCO3": [214, 150, 300, 210],
            "Cl": [12, 85, 15, 25],
            "SO4": [8, 25, 12, 20],
            "NO3": [4, 92, 2, 10],
            "F": [0.4, 0.3, 2.6, 1.2],
            "As (µg/L)": ["<1", "<1", "4", "<1"],
        }
    )
    water = wx.WaterQuality().fit(lab)
    figure, axes = plt.subplots(
        1, 2, figsize=(14, 6.4), layout="constrained"
    )
    water.plot(ax=axes[0])
    water.plot("limits", ax=axes[1])
    save(figure, "user_guide/water_piper_and_limits.png")


def make_years():
    """One borehole over four years."""
    dates = pd.DataFrame(
        {
            "site": ["2023", "2024", "2025", "2026"],
            "Ca": [52, 55, 58, 60],
            "Mg": [13, 14, 16, 18],
            "Na": [20, 28, 36, 45],
            "K": [3, 4, 5, 6],
            "HCO3": [205, 190, 170, 150],
            "Cl": [18, 38, 60, 85],
            "SO4": [10, 15, 20, 25],
            "NO3": [15, 38, 64, 92],
        }
    )
    water = wx.WaterQuality().fit(dates)
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(13, 6), layout="constrained"
    )
    ratio = water.ratios_.pivot_table(
        index="site", columns="substance", values="ratio"
    )
    for name, color in {
        "nitrate": "#d55e00",
        "hardness": "#0072b2",
        "chloride": "#009e73",
    }.items():
        left.plot(
            ratio.index, ratio[name], "o-", color=color, label=name
        )
    left.axhline(1, color="0.3", linestyle="--")
    left.set(xlabel="Year", ylabel="Value divided by its limit")
    left.legend()
    water.plot(ax=right)
    save(figure, "user_guide/water_with_time.png")


if __name__ == "__main__":
    make_piper_and_limits()
    make_years()
