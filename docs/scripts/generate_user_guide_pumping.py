"""Draw the figure of the page about pumping tests."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import exp1

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / name
    file.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def simulate_test():
    """The drawdown at 25 m from a borehole that gives 6 m3/h."""
    rng = np.random.default_rng(1)
    time = np.array(
        [1, 2, 3, 5, 8, 12, 20, 30, 45, 60, 90, 120]
        + [180, 240, 360, 480, 720]
    )
    transmissivity, storativity = 4e-4, 3e-4
    u = 25**2 * storativity / (4 * transmissivity * time * 60)
    drawdown = 6 / 3600 / (4 * np.pi * transmissivity) * exp1(u)
    drawdown += rng.normal(0, 0.01, time.size)
    return pd.DataFrame({"time": time, "drawdown": drawdown.round(3)})


def make_tests():
    """A constant-rate test beside a step test."""
    steps = pd.DataFrame(
        {"flow": [2, 4, 6, 8], "drawdown": [2.4, 5.5, 9.7, 14.7]}
    )
    figure, axes = plt.subplots(
        1, 2, figsize=(11, 4.4), layout="constrained"
    )
    test = wx.PumpingTest()
    test.fit(simulate_test(), pumping_rate=6, radius=25).plot(axes[0])
    wx.StepDrawdownTest().fit(steps).plot(axes[1])
    save(figure, "user_guide/pumping_and_step_tests.png")


if __name__ == "__main__":
    make_tests()
