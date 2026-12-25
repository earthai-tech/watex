"""Draw the figure of the page about the choice of layers."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress

import watex as wx
from watex.forward import LayeredEarth

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / "user_guide" / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def draw_layers(ax, rho, thickness, **style):
    """Draw the resistivity of the layers against the depth."""
    depth = np.repeat(np.cumsum([0, *thickness, 1000]), 2)[1:-1]
    ax.plot(np.repeat(rho, 2), depth, **style)


def draw_equivalence():
    """Three grounds that a sounding cannot separate."""
    ab2 = np.geomspace(1, 200, 15)
    thin = LayeredEarth([100, 10, 500], [10, 2])
    noise = np.random.default_rng(0).normal(0, 0.03, len(ab2))
    rho = thin.response(ab2) * np.exp(noise)
    data = pd.DataFrame({"ab2": ab2, "resistivity": rho})
    ves = wx.VerticalSounding(error=0.03).fit(data)
    grounds = {
        "2 m at 10 ohm.m, the truth": thin,
        "4 m at 20 ohm.m": LayeredEarth([100, 20, 500], [10, 4]),
        "Found by WATex": LayeredEarth(
            ves.resistivity_, ves.thickness_
        ),
    }
    styles = [
        {"color": "#0a3d56", "linestyle": "-", "linewidth": 5},
        {"color": "#35b1e4", "linestyle": "-", "linewidth": 2.5},
        {"color": "#f7931e", "linestyle": "--", "linewidth": 2},
    ]
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(10, 4.6), layout="constrained"
    )
    fine = np.linspace(1, 200, 400)
    for (name, ground), style in zip(
        grounds.items(), styles, strict=True
    ):
        draw_layers(
            left, ground.resistivity, ground.thickness, **style
        )
        right.plot(fine, ground.response(fine), label=name, **style)
    right.plot(ab2, rho, "ko", label="Measured")
    left.set(
        xscale="log",
        ylim=(25, 0),
        xlabel="Resistivity (ohm.m)",
        ylabel="Depth (m)",
        title="Three grounds",
    )
    right.set(
        yscale="log",
        xlabel="AB/2 (m)",
        ylabel="Apparent resistivity (ohm.m)",
        title="Their curves",
    )
    right.legend(loc="lower right")
    for ax in (left, right):
        ax.grid(color="0.85")
        ax.grid(which="minor", color="0.93", linewidth=0.6)
    save(figure, "sounding_equivalence.png")


if __name__ == "__main__":
    draw_equivalence()
