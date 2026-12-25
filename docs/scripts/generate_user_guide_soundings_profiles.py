"""Correct a simulated sounding and a simulated profile."""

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


def make_sounding():
    """Rock at 20 m, a jump of MN and two wrong readings."""
    random = np.random.default_rng(0)
    ab2 = [1, 1.5, 2, 3, 4, 6, 4, 6, 8, 10, 15, 20, 30]
    ab2 = np.array([*ab2, 20, 30, 40, 60, 80, 100, 150])
    mn2 = np.repeat([0.3, 1, 5], [6, 7, 7])
    ground = LayeredEarth([150, 30, 1000], [2, 18])
    rho = ground.response(ab2, mn2)
    rho = rho * np.exp(random.normal(0, 0.02, 20))
    rho[mn2 == 5] *= 1.3
    rho[9] *= 2
    rho[18] *= 0.5
    return pd.DataFrame(
        {"ab2": ab2, "mn2": mn2, "resistivity": rho.round(1)}
    )


def make_profile():
    """A fracture at 200 m, two wrong readings and two holes."""
    random = np.random.default_rng(0)
    station = np.arange(0, 400, 10)
    rho = 300 * np.exp(-0.9 * np.exp(-(((station - 200) / 20) ** 2)))
    rho = rho * np.exp(random.normal(0, 0.05, 40))
    rho[[8, 31]] *= [3, 0.4]
    line = pd.DataFrame(
        {"station": station, "resistivity": rho.round()}
    )
    return line.drop(index=[13, 25, 26])


def draw_corrections():
    """Both kinds of data, before and after."""
    figure, axes = plt.subplots(
        1, 2, figsize=(12, 4.8), layout="constrained"
    )
    steps = [("spikes", {}), ("segments", {"to": "smallest"})]
    wx.DataProcessor(steps).fit(make_sounding()).plot(axes=axes[0])
    steps = ["spikes", "missing", "smooth"]
    wx.DataProcessor(steps).fit(make_profile()).plot(axes=axes[1])
    save(figure, "soundings_profiles_corrected.png")


if __name__ == "__main__":
    draw_corrections()
