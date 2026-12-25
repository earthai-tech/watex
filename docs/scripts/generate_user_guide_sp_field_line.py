"""Draw the figure of the page about field profiles."""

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


def draw_move():
    """The profile with a step, and the repaired one."""
    x = np.arange(0, 301, 5.0)
    noise = np.random.default_rng(3).normal(0, 1.5, x.size)
    true = -45 * (1 + ((x - 90) / 15) ** 2) ** -1.5 + noise
    step = np.where(x >= 150, 25, 0)
    figure, axes = plt.subplots(
        2, 1, figsize=(9, 9), layout="constrained"
    )
    views = {"The base moved at 150 m": step, "Joined": 0}
    for ax, (title, added) in zip(axes, views.items(), strict=True):
        line = pd.DataFrame({"station": x, "potential": true + added})
        wx.SelfPotential().fit(line).plot(ax)
        ax.set_title(title, loc="left")
    save(figure, "sp_base_moved.png")


if __name__ == "__main__":
    draw_move()
