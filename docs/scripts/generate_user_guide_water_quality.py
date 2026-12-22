"""Draw the figure of the page about water quality."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / name
    file.parent.mkdir(parents=True, exist_ok=True)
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


if __name__ == "__main__":
    make_piper_and_limits()
