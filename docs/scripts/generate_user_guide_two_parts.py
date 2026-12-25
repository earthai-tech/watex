"""Draw the figures of the page about the two parts of a curve."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import lfilter

import watex as wx

SOURCE = Path(__file__).parents[1] / "source"
DATA = SOURCE / "user_guide" / "rivers" / "data" / "daily_river.csv"
LIMIT, SHIFT = 240, 150


def wander(random, number, memory):
    """Give values that look like the one of the day before."""
    steps = np.sqrt(1 - memory**2) * random.normal(size=number)
    steps[0] /= np.sqrt(1 - memory**2)
    return lfilter([1], [1, -memory], steps)


def matter_of(flow):
    """Give the invented law: slow, then fast and bent."""
    low = 0.05 * np.minimum(flow, LIMIT)
    more = (np.maximum(flow, LIMIT) - SHIFT) / (LIMIT - SHIFT)
    return low * more**1.4


def make_river(seed=3, years=12):
    """Invent a river with one value each day."""
    random = np.random.default_rng(seed)
    dates = pd.date_range("2013-01-01", periods=round(365.25 * years))
    flow = 210 * np.exp(0.6 * wander(random, len(dates), 0.96))
    noise = np.exp(0.45 * wander(random, len(dates), 0.85))
    return pd.DataFrame(
        {
            "date": dates,
            "flow": flow.round(1),
            "concentration": (matter_of(flow) * noise).round(1),
        }
    )


def save(ax, name):
    """Save a figure where the page looks for it."""
    file = SOURCE / "images" / "user_guide" / name
    ax.figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(ax.figure)


def main():
    """Write the river and draw the figures."""
    make_river().to_csv(DATA, index=False)
    save(wx.SedimentRating().fit(DATA).plot(), "river_two_parts.png")
    river = wx.read_river(DATA)
    x, y = river["flow"], river["concentration"]
    flow = np.geomspace(x.min(), x.max(), 300)
    _, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(x, y, ".", color="0.82", ms=3, label="Each day")
    for options, color, label in (
        ({"parts": 1}, "#7b3294", "One line"),
        ({"shift": 0}, "#1f77b4", "Two straight parts"),
        ({"shift": "find"}, "#c0392b", "Second part bent by Q$_0$"),
    ):
        rating = wx.SedimentRating(**options).fit(DATA)
        ax.loglog(
            flow, rating.predict(flow), color=color, lw=2, label=label
        )
    ax.set_xlabel("Flow (m$^3$/s)")
    ax.set_ylabel("Suspended matter (mg/L)")
    ax.grid(color="0.92")
    ax.legend(frameon=False)
    save(ax, "river_three_curves.png")


if __name__ == "__main__":
    main()
