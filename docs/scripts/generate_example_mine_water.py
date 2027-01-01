"""Figures of the page "Water of a mine for a village"."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images" / "examples"


def save(ax, name):
    """Save a figure where the page looks for it."""
    ax.figure.savefig(IMAGES / name, dpi=150, bbox_inches="tight")
    plt.close(ax.figure)


def main():
    """Draw the shares of the water and the cost of the service."""
    mine = wx.simulate_mine_water()
    shares = wx.WaterShares(
        {"drinking": 300, "irrigation": 100},
        recovery={"drinking": 0.75},
    ).fit(mine.flow)
    save(shares.plot(), "mine_water_shares.png")
    lines = pd.DataFrame(
        [
            ("water sold", "income", "m3", 500, 450, 520, None),
            ("chemicals", "cost", "m3", 130, 100, 180, None),
            ("energy", "cost", "m3", 70, 55, 100, None),
            ("staff", "cost", "year", 15e6, 14e6, 18e6, None),
            ("analyses", "cost", "year", 5e6, 4e6, 8e6, None),
            ("plant", "investment", None, 60e6, 50e6, 90e6, 12),
        ],
        columns=[
            *("name", "kind", "basis", "amount", "low", "high"),
            "life",
        ],
    )
    cost = wx.ServiceCost(300, load=(0.6, 0.85, 1)).fit(lines)
    save(cost.plot(), "mine_water_cost.png")


if __name__ == "__main__":
    main()
