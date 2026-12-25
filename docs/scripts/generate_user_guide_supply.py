"""Draw the figures of the page on the water supply of villages."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"

VILLAGES = pd.DataFrame(
    {
        "site": ["A", "B", "C", "D", "E", "F"],
        "population": [800, 2000, 2600, 1500, 3100, 1200],
        "flow": [6.0, 5.8, 4.0, np.nan, 11.0, 3.4],
    }
)
DETAILS = {
    "growth": [2.5, 3.5, 3, 3, 4, 2],
    "dry_season": [0.9, 0.7, 0.8, 1, 0.9, 0.6],
    "outage_days": [5, 40, 10, 0, 15, 60],
}
SURVEY = pd.DataFrame(
    {
        "site": ["A", "B", "C", "D", "E", "F"],
        "distance": [150, 400, 900, 700, 300, 600],
        "queue_time": [10, 35, 55, np.nan, 20, 50],
        "outage_days": [5, 40, 10, np.nan, 15, 60],
    }
)


def save(ax, name):
    """Write a figure of the page."""
    file = IMAGES / "user_guide" / f"supply_{name}.png"
    dress(ax.figure)
    ax.figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(ax.figure)


def make_figures():
    """The risk, one village, and the priority."""
    supply = wx.SupplyForecast(growth=3).fit(VILLAGES)
    save(supply.plot(), "risk")
    save(supply.plot("site", site="B"), "village")
    dry = wx.SupplyForecast(decline=1).fit(VILLAGES.assign(**DETAILS))
    table = SURVEY.merge(dry.to_frame(), on="site")
    save(wx.PriorityIndex(n_first=2).fit(table).plot(), "priority")


if __name__ == "__main__":
    make_figures()
