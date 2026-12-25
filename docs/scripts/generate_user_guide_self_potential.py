"""Draw the figures of the page about self-potential."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def make_source():
    """One sphere, a drift and some noise."""
    rng = np.random.default_rng(3)
    x = np.arange(0, 301, 5.0)
    sphere = -60 * (1 + ((x - 90) / 15) ** 2) ** -1.5
    drift = 0.03 * x
    measured = sphere + drift + rng.normal(0, 1.5, x.size)
    line = pd.DataFrame({"station": x, "potential": measured.round(1)})
    figure, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    wx.SelfPotential().fit(line).plot(ax)
    save(figure, "user_guide/sp_one_source.png")


def make_flow():
    """Water that leaves at 80 m and comes back at 200 m."""
    rng = np.random.default_rng(3)
    x = np.arange(0, 301, 5.0)
    leaves = np.log(np.hypot(x - 80, 15))
    arrives = np.log(np.hypot(x - 200, 18))
    measured = 25 * (leaves - arrives) + rng.normal(0, 1, x.size)
    line = pd.DataFrame({"station": x, "potential": measured.round(1)})
    flow = wx.SPSection().fit(line, resistivity=100)
    save(flow.plot().figure, "user_guide/sp_water_flow.png")


def two_sources():
    """A sphere and a channel, with noise of 1.5 mV."""
    x = np.arange(0, 301, 5.0)
    total = -60 * (1 + ((x - 90) / 15) ** 2) ** -1.5 + 0.03 * x
    total -= 35 * 20**2 / ((x - 210) ** 2 + 20**2)
    total += np.random.default_rng(1).normal(0, 1.5, x.size)
    return pd.DataFrame({"station": x, "potential": total})


def make_two_sources():
    """The model, and what one or all the sources leave."""
    line = two_sources()
    figure, (above, below) = plt.subplots(
        2, 1, figsize=(9, 7.5), layout="constrained"
    )
    both = wx.SelfPotential().fit(line)
    both.plot(above)
    one = wx.SelfPotential(n_sources=1).fit(line)
    for model, color, name in (
        (one, "#f7931e", "one source"),
        (both, "#15458f", "all the sources"),
    ):
        table = model.data_
        below.plot(
            table["station"],
            table["potential"] - table["predicted"],
            "o-",
            color=color,
            label=f"With {name}",
        )
    below.axhline(0, color="0.3")
    below.set(xlabel="Distance (m)", ylabel="What is left (mV)")
    below.annotate(
        "false source",
        (119, -5),
        xytext=(135, -20),
        arrowprops={"arrowstyle": "->"},
    )
    below.legend(loc="lower left")
    save(figure, "user_guide/sp_two_sources.png")


def make_errors():
    """The same profile, followed more or less closely."""
    rng = np.random.default_rng(3)
    x = np.arange(0, 301, 5.0)
    leaves = np.log(np.hypot(x - 80, 15))
    arrives = np.log(np.hypot(x - 200, 18))
    measured = 25 * (leaves - arrives) + rng.normal(0, 1, x.size)
    line = pd.DataFrame({"station": x, "potential": measured.round(1)})
    figure, axes = plt.subplots(
        3, 1, figsize=(9, 9), layout="constrained"
    )
    for ax, error in zip(axes, (0.5, 2, 6), strict=True):
        flow = wx.SPSection(error=error).fit(line, resistivity=100)
        flow.plot("section", ax, title=f"error = {error} mV")
    save(figure, "user_guide/sp_error.png")


if __name__ == "__main__":
    make_source()
    make_flow()
    make_two_sources()
    make_errors()
