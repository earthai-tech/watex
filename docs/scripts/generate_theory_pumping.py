"""Draw the figure of the theory page about pumping tests."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _look import dress
from scipy.special import exp1

IMAGES = Path(__file__).parents[1] / "source" / "images"
BLUE, ORANGE, GREEN = "#15458f", "#d9670a", "#3f8f5b"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


FLOW, RADIUS, STORATIVITY = 6 / 3600, 25, 3e-4


def drawdown(minutes, transmissivity):
    """Return the drawdown of the Theis model (m)."""
    u = RADIUS**2 * STORATIVITY / (240 * transmissivity * minutes)
    return FLOW / (4 * np.pi * transmissivity) * exp1(u)


def make_curves():
    """Three aquifers, then the straight line on one of them."""
    minutes = np.logspace(0, 3.5, 200)
    figure, axes = plt.subplots(
        1, 2, figsize=(10, 4.2), layout="constrained"
    )
    for t, color in zip(
        (2e-4, 4e-4, 8e-4), (ORANGE, BLUE, GREEN), strict=True
    ):
        axes[0].plot(
            minutes,
            drawdown(minutes, t),
            color=color,
            label=f"{t:.0e}",
        )
    axes[0].legend(title="Transmissivity (m2/s)", frameon=False)

    t = 4e-4
    axes[1].plot(
        minutes, drawdown(minutes, t), color=BLUE, label="Theis"
    )
    scale = 2.25 * t * 60 / (RADIUS**2 * STORATIVITY)
    line = FLOW / (4 * np.pi * t) * np.log(scale * minutes)
    axes[1].plot(minutes, line, "k--", lw=1, label="Straight line")
    valid = RADIUS**2 * STORATIVITY / (240 * t * 0.01)
    axes[1].axvspan(valid, minutes[-1], color="0.92", label="u < 0.01")
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.set(xscale="log", xlabel="Time (min)", ylim=(None, 0))
        ax.set_ylim(ax.dataLim.y1 * 1.05, 0)
        ax.set_ylabel("Drawdown (m)")
        ax.grid(color="0.93")
    save(figure, "theory/theis_and_straight_line.png")


if __name__ == "__main__":
    make_curves()
