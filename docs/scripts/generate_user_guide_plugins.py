"""Draw the figure of the page about plug-ins."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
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


def draw_roughness():
    """The three lines of Gbalo, and how much they change."""
    figure, ax = plt.subplots(figsize=(9, 4.4), layout="constrained")
    colors = ("#15458f", "#f7931e", "#777777")
    for number, color in enumerate(colors, start=1):
        line = wx.datasets.load_gbalo(line=number)
        steps = np.diff(np.log(line["resistivity"]))
        value = np.sqrt(np.mean(steps**2))
        ax.semilogy(
            line["station"],
            line["resistivity"],
            "o-",
            color=color,
            label=f"L{number}, roughness {value:.2f}",
        )
    ax.set(xlabel="Station (m)", ylabel="Resistivity (ohm.m)")
    ax.legend()
    ax.grid(color="0.9")
    save(figure, "plugin_roughness.png")


if __name__ == "__main__":
    draw_roughness()
