"""Figure of the page "An alert in the night"."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images" / "examples"


def main():
    """Draw the pH of the third station until the alert."""
    river = wx.simulate_station(60, sites=3)
    now = pd.Timestamp("2026-06-24 12:30")
    records = wx.read_station(river.records)
    records = records[records["date"] <= now]
    watch = wx.WaterWatch({"turbidity": 400, "ph": (4.5, 9.5)})
    watch.fit(records, visits=river.visits, site="S3")
    ax = watch.plot("ph")
    ax.figure.savefig(
        IMAGES / "water_station_ph.png", dpi=150, bbox_inches="tight"
    )
    plt.close(ax.figure)


if __name__ == "__main__":
    main()
