"""Draw the figure of the page about the depth of the inflows."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from _look import dress

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"

WEATHERED = [32, 41, 28, 36, 22, 45, 30, 38, 26, 34, 40, 29, 35, 31]
DEPTH = [66, 82, 60, 75, 70, 90, 62, 80, 85, 72, 98, 64, 78, 92]
INFLOWS = [
    *("48", "58 - 74", "42", "55", None, "71", "46 - 57", "62"),
    *("38", "51 - 66", "88", "49", "60 - 70", None),
]
FLOW = [2.4, 5, 1.1, 0.8, None, 3, 6, 1.5, 0.7, 4, 0.9, 2, 7, None]


if __name__ == "__main__":
    field = pd.DataFrame(
        {
            "Forage": [f"F{i}" for i in range(1, 15)],
            "Altération (m)": WEATHERED,
            "Totale (m)": DEPTH,
            "AE (m)": INFLOWS,
            "Q (m3/h)": FLOW,
        }
    )
    boreholes = wx.read_boreholes(field)
    ax = wx.InflowDepth(share=0.8).fit(boreholes).plot()
    dress(ax.figure)
    ax.figure.savefig(
        IMAGES / "user_guide" / "inflow_depth.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(ax.figure)
