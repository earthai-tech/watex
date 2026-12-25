"""Draw the figures of the page about the reading of a line."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / "user_guide" / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def simulate_contact():
    """Two rocks with a contact at 145 m, and 10 percent of noise."""
    level = np.repeat([150.0, 450.0], [15, 20])
    noise = np.random.default_rng(4).normal(0, 0.1, 35)
    return pd.DataFrame(
        {
            "station": np.arange(35) * 10,
            "resistivity": level * np.exp(noise),
        }
    )


def resistive_start():
    """Return a line that leaves a very resistive rock at 95 m."""
    rock = [1400, 1500, 1620, 1480, 1550, 1390, 1460, 1510, 1430, 1380]
    cover = [210, 150, 140, 95, 150, 160, 145, 70, 130, 155, 165]
    return pd.DataFrame(
        {"station": range(0, 210, 10), "resistivity": rock + cover}
    )


if __name__ == "__main__":
    line = wx.datasets.load_gbalo(line=3)
    erp = wx.ResistivityProfiling(constraints={360: "waste site"})
    ax = erp.fit(line).interpret().plot()
    save(ax.figure, "profiling_interpretation.png")
    figure, axes = plt.subplots(
        1, 2, figsize=(14, 4.6), layout="constrained"
    )
    found = erp.interpret()
    found.plot(axes[0], smooth=True)
    found.plot(
        axes[1],
        smooth=5,
        line_color="darkgreen",
        line_style="dashed",
    )
    save(figure, "profiling_smooth.png")
    figure, axes = plt.subplots(
        1, 2, figsize=(14, 4.6), layout="constrained"
    )
    contrast = wx.ResistivityProfiling().fit(resistive_start())
    for ax, scale in zip(axes, ("linear", "log"), strict=True):
        contrast.plot(ax, yscale=scale)
    save(figure, "profiling_log.png")
    erp = wx.ResistivityProfiling().fit(simulate_contact())
    save(erp.interpret().plot().figure, "profiling_zones.png")
