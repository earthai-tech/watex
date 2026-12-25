"""Draw the figure of the page about pumping tests."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress
from scipy.special import exp1

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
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


def draw_duration():
    """What a short test would have said about the rest."""
    field = simulate_test()
    first = field[field["time"] <= 30]
    short = wx.PumpingTest().fit(first, pumping_rate=6, radius=25)
    long = wx.PumpingTest().fit(field, pumping_rate=6, radius=25)
    time = np.geomspace(1, 900, 200)
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(11, 4.4), layout="constrained"
    )
    left.plot(field["time"], field["drawdown"], "o", color="0.6")
    left.plot(first["time"], first["drawdown"], "o", color="#f7931e")
    left.plot(time, short.predict(time), color="#f7931e")
    left.plot(time, long.predict(time), "--", color="#15458f")
    left.axvline(30, color="0.5", linestyle=":")
    left.set(xscale="log", xlabel="Time (min)", ylabel="Drawdown (m)")
    left.invert_yaxis()
    for test, color, name in (
        (short, "#f7931e", "Fitted on 30 min"),
        (long, "#15458f", "Fitted on 12 h"),
    ):
        away = field["drawdown"] - test.predict(field["time"])
        right.plot(
            field["time"], 100 * away, "o-", color=color, label=name
        )
    right.axhline(0, color="0.3")
    right.set(
        xscale="log",
        xlabel="Time (min)",
        ylabel="Measured minus model (cm)",
    )
    right.legend()
    save(figure, "user_guide/pumping_duration.png")


def draw_methods():
    """The straight line and the recovery."""
    rising = pd.DataFrame(
        {
            "time": [2, 5, 10, 30, 60],
            "drawdown": [2.1, 1.7, 1.4, 0.9, 0.7],
        }
    )
    figure, axes = plt.subplots(
        1, 2, figsize=(11, 4.4), layout="constrained"
    )
    line = wx.PumpingTest(method="cooper_jacob")
    line.fit(simulate_test(), pumping_rate=6, radius=25).plot(axes[0])
    back = wx.PumpingTest(method="recovery")
    back.fit(rising, pumping_rate=6, pumping_time=240).plot(axes[1])
    save(figure, "user_guide/pumping_methods.png")


def draw_flows():
    """The drawdown at each flow, against the one we accept."""
    steps = pd.DataFrame(
        {"flow": [2, 4, 6, 8], "drawdown": [2.4, 5.5, 9.7, 14.7]}
    )
    borehole = wx.StepDrawdownTest().fit(steps)
    flow = np.linspace(0.2, 11, 100)
    figure, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    ax.plot(flow, borehole.predict(flow), color="#15458f")
    ax.plot(steps["flow"], steps["drawdown"], "o", color="#15458f")
    ax.axhline(12, color="#d55e00", linestyle="--")
    ax.text(0.3, 11.6, "Limit of 12 m", color="#d55e00")
    ax.axvspan(8, 11, color="0.92")
    ax.set(
        xlabel="Flow (m3/h)",
        ylabel="Drawdown (m)",
        xlim=(0, 11),
        ylim=(27, 0),
    )
    ax.grid(color="0.9")
    save(figure, "user_guide/pumping_choose_flow.png")


if __name__ == "__main__":
    make_tests()
    draw_duration()
    draw_methods()
    draw_flows()
