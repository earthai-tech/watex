"""Draw the figures of the page about maps of parallel lines."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress

import watex as wx
from watex.survey import gradient_factor

IMAGES = Path(__file__).parents[1] / "source" / "images"


def measure():
    """Simulate eleven lines over a fracture zone and some clay."""
    random = np.random.default_rng(0)
    line, station = (
        a.ravel()
        for a in np.meshgrid(
            np.arange(-500, 501, 100.0), np.arange(-490, 491, 20.0)
        )
    )
    band = np.exp(-(((0.8 * station + 0.6 * line - 60) / 45) ** 2))
    clay = np.exp(
        -(((station + 260) ** 2 + (line - 250) ** 2) / 110**2)
    )
    rho = 4000 / (1 + 5 * band + 9 * clay)
    noise = np.exp(random.normal(0, 0.05, (2, line.size)))
    factor = gradient_factor(station, line, ab=2000, mn=20)
    table = pd.DataFrame(
        {
            "line": line,
            "station": station,
            "voltage": 1000 * 0.5 * rho * noise[0] / factor,
            "current": 0.5,
            "chargeability": (3 + 2 * band + 9 * clay) * noise[1],
            "easting": 460000 + 0.77 * line + 0.64 * station,
            "northing": 790000 + 0.64 * line - 0.77 * station,
        }
    )
    return table.sort_values(["line", "station"], ignore_index=True)


def draw_maps():
    survey = wx.read_gradient(measure(), ab=2000, mn=20)
    figure, axes = plt.subplots(
        1, 2, figsize=(13, 5.6), layout="constrained"
    )
    names = {
        "resistivity": "Apparent resistivity (ohm.m)",
        "chargeability": "Chargeability (mV/V)",
    }
    survey = survey.rename(columns=names)
    for ax, name in zip(axes, names, strict=True):
        wx.plot_map(
            survey,
            color=names[name],
            log=name == "resistivity",
            surface=True,
            cmap="viridis" if name == "resistivity" else "magma",
            ax=ax,
        )
        ax.set_title(name.capitalize(), loc="left")
    file = IMAGES / "user_guide" / "profiling_parallel_lines.png"
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def draw_axes():
    # The same survey as the example of the page.
    random = np.random.default_rng(0)
    line, station = (
        a.ravel()
        for a in np.meshgrid(
            np.arange(-500, 501, 100), np.arange(-490, 491, 20)
        )
    )
    band = np.exp(-(((0.8 * station + 0.6 * line - 60) / 45) ** 2))
    clay = np.exp(
        -(((station + 260) ** 2 + (line - 250) ** 2) / 110**2)
    )
    noise = np.exp(random.normal(0, 0.05, (2, line.size)))
    survey = pd.DataFrame(
        {
            "line": line,
            "station": station,
            "resistivity": 4000 / (1 + 5 * band + 9 * clay) * noise[0],
            "chargeability": (3 + 2 * band + 9 * clay) * noise[1],
            "easting": 460000 + 0.77 * line + 0.64 * station,
            "northing": 790000 + 0.64 * line - 0.77 * station,
        }
    )
    ax = wx.ResistivityMap().fit(survey).plot()
    dress(ax.figure)
    ax.figure.savefig(
        IMAGES / "user_guide" / "profiling_axes.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(ax.figure)


if __name__ == "__main__":
    draw_maps()
    draw_axes()
