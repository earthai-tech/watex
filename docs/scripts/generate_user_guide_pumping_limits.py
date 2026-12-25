"""Draw the figure of the page about the limits of an aquifer."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _look import dress
from scipy.special import exp1

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / "user_guide" / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def fall(radius, minutes):
    """Return the drawdown at a distance, by the model of Theis."""
    transmissivity, storativity, flow = 4e-4, 3e-4, 6 / 3600
    u = radius**2 * storativity / (4 * transmissivity * 60 * minutes)
    return flow / (4 * np.pi * transmissivity) * exp1(u)


def draw_limits():
    """The drawdown without a limit, with a wall, with a river."""
    time = np.geomspace(1, 2880, 200)
    alone, other = fall(25, time), fall(275, time)
    curves = {
        "Wall at 150 m": (alone + other, "#d55e00"),
        "No limit": (alone, "#333333"),
        "River at 150 m": (alone - other, "#0072b2"),
    }
    figure, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    for name, (depth, color) in curves.items():
        ax.plot(time, depth, color=color, linewidth=2.5, label=name)
    ax.axvline(240, color="0.4", linestyle="--")
    ax.set(
        xscale="log",
        xlabel="Time (min)",
        ylabel="Drawdown (m)",
        ylim=(3.2, 0),
    )
    ax.grid(color="0.88")
    ax.grid(which="minor", color="0.95")
    ax.legend(loc="lower left")
    save(figure, "pumping_limits.png")


if __name__ == "__main__":
    draw_limits()
