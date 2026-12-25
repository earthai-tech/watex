"""Draw the seven shapes of an anomaly."""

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


HIGH, LOW = 1000, 300
CURVES = {
    "V": ([0, 110, 150, 190, 290], [HIGH, HIGH, LOW, HIGH, HIGH]),
    "H": (
        [0, 110, 120, 180, 190, 290],
        [HIGH, HIGH, LOW, LOW, HIGH, HIGH],
    ),
    "W": (
        [0, 100, 120, 150, 180, 200, 290],
        [HIGH, HIGH, LOW, 700, 320, HIGH, HIGH],
    ),
    "C": ([0, 120, 170, 290], [HIGH, HIGH, LOW, 310]),
    "K": (
        [0, 100, 130, 160, 190, 290],
        [HIGH, HIGH, LOW, 550, 320, 400],
    ),
    "M": (
        [0, 80, 120, 150, 180, 220, 290],
        [LOW, LOW, HIGH, 600, HIGH, LOW, LOW],
    ),
}


def draw_shapes():
    """One simulated profile for each letter."""
    x = np.arange(0, 300, 10.0)
    lines = {name: np.interp(x, *c) for name, c in CURVES.items()}
    round_low = np.sqrt(np.clip(1 - ((x - 150) / 55) ** 2, 0, None))
    lines["U"] = HIGH - (HIGH - LOW) * round_low
    figure, axes = plt.subplots(
        2, 4, figsize=(13, 5.6), sharey=True, layout="constrained"
    )
    for ax, name in zip(axes.flat, "VUHWCKM", strict=False):
        line = pd.DataFrame({"station": x, "resistivity": lines[name]})
        # The dip of M is not the lowest value of its line.
        station = 150 if name == "M" else None
        erp = wx.ResistivityProfiling(station=station).fit(line)
        if erp.shape_ != name:
            raise RuntimeError(f"{name} was read as {erp.shape_}")
        erp.plot(ax)
        ax.set(xlabel="Station (m)", ylabel="")
        ax.get_legend().remove()
    for row in axes:
        row[0].set_ylabel("Resistivity (ohm.m)")
    axes[1, 3].axis("off")
    save(figure, "profiling_shapes.png")


if __name__ == "__main__":
    draw_shapes()
