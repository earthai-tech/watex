"""Draw the figures of the page about the shapes on a map."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"


def measure():
    """The survey of the page: a wide zone, a contact and a pocket."""
    random = np.random.default_rng(0)
    line, station = (
        a.ravel()
        for a in np.meshgrid(
            np.arange(0, 281, 40), np.arange(0, 501, 10)
        )
    )
    zone = 1 / (1 + ((station - 130 - 0.2 * line) / 40) ** 6)
    contact = 1 / (1 + np.exp(-(station - 330 - 0.2 * line) / 8))
    pocket = 1.2 * np.exp(-(((station - 240) / 15) ** 2))
    rho = 900 * np.exp(
        -1.2 * zone - 1.6 * contact - pocket * (line == 40)
    )
    return pd.DataFrame(
        {
            "line": line,
            "station": station,
            "resistivity": rho
            * np.exp(random.normal(0, 0.05, line.size)),
        }
    )


def save(figure, name):
    dress(figure)
    figure.savefig(
        IMAGES / "user_guide" / name, dpi=150, bbox_inches="tight"
    )
    plt.close(figure)


def draw_maps():
    model = wx.ResistivityMap().fit(measure())
    figure, axes = plt.subplots(
        1, 2, figsize=(13, 6.4), layout="constrained"
    )
    model.plot(axes[0], kinds=(), isolines=True, cmap="jet")
    model.plot(axes[1], kind="profiles", kinds=())
    axes[0].set_title("Iso-resistivity map", loc="left")
    axes[1].set_title("Profiles at their places", loc="left")
    save(figure, "profiling_isolines_and_profiles.png")
    figure, axes = plt.subplots(
        1, 2, figsize=(13, 6.4), layout="constrained"
    )
    model.plot(axes[0], kind="shapes")
    model.plot(axes[1], kind="types")
    axes[0].set_title("Shapes", loc="left")
    axes[1].set_title("Types", loc="left")
    save(figure, "profiling_shapes_map.png")


if __name__ == "__main__":
    draw_maps()
