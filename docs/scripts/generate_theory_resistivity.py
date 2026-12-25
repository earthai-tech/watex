"""Draw the figure of the theory page about resistivity."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _look import dress

from watex.forward import LayeredEarth

IMAGES = Path(__file__).parents[1] / "source" / "images"
BLUE, ORANGE = "#15458f", "#d9670a"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def make_ohmic_area():
    """Fresh rock, and the same with a fractured layer."""
    ab2 = np.logspace(0, np.log10(200), 60)
    start = 20
    fresh = LayeredEarth([150, 40, 3000], [2, 18]).response(ab2)
    fractured = LayeredEarth([150, 40, 120, 3000], [2, 18, 25])
    figure, axes = plt.subplots(
        1, 2, figsize=(10, 4.2), sharey=True, layout="constrained"
    )
    for ax, curve, color, title in (
        (axes[0], fresh, BLUE, "Fresh rock"),
        (axes[1], fractured.response(ab2), ORANGE, "Fractured rock"),
    ):
        far = ab2 >= start
        first = np.interp(start, ab2, curve)
        line = first * ab2[far] / start
        ax.plot(ab2, curve, color=color, lw=2, label="Sounding")
        ax.plot(ab2[far], line, "k--", lw=1, label="Insulating rock")
        ax.fill_between(
            ab2[far],
            curve[far],
            line,
            color="0.88",
            label="Ohmic area",
        )
        ax.set(xscale="log", yscale="log", title=title)
        ax.set_xlabel("AB/2 (m)")
        ax.grid(which="both", color="0.93")
        ax.legend(frameon=False)
    axes[0].set_ylabel("Apparent resistivity (ohm.m)")
    save(figure, "theory/sounding_ohmic_area.png")


if __name__ == "__main__":
    make_ohmic_area()
