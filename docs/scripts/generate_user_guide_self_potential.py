"""Draw the figures of the page about self-potential."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / name
    file.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def make_source():
    """One sphere, a drift and some noise."""
    rng = np.random.default_rng(3)
    x = np.arange(0, 301, 5.0)
    sphere = -60 * (1 + ((x - 90) / 15) ** 2) ** -1.5
    drift = 0.03 * x
    measured = sphere + drift + rng.normal(0, 1.5, x.size)
    line = pd.DataFrame({"station": x, "potential": measured.round(1)})
    figure, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    wx.SelfPotential().fit(line).plot(ax)
    save(figure, "user_guide/sp_one_source.png")


def make_flow():
    """Water that leaves at 80 m and comes back at 200 m."""
    rng = np.random.default_rng(3)
    x = np.arange(0, 301, 5.0)
    leaves = np.log(np.hypot(x - 80, 15))
    arrives = np.log(np.hypot(x - 200, 18))
    measured = 25 * (leaves - arrives) + rng.normal(0, 1, x.size)
    line = pd.DataFrame({"station": x, "potential": measured.round(1)})
    flow = wx.SPSection().fit(line, resistivity=100)
    save(flow.plot().figure, "user_guide/sp_water_flow.png")


if __name__ == "__main__":
    make_source()
    make_flow()
