"""Draw the figure of the page about the number of boreholes."""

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


def draw_budget():
    """Expected and real successes, in the order of the ranking."""
    known = wx.datasets.load_bagoue()
    known = known[known["flow"] > 0]
    learn = known.sample(320, random_state=0)
    hidden = known.drop(learn.index)
    study = wx.GroundwaterExploration(
        features=["power", "magnitude", "shape", "type", "geology"],
        minimum_flow=3.0,
        random_state=0,
    )
    sites = study.fit(learn).predict(hidden.drop(columns="flow"))
    flow = hidden.set_index("borehole")["flow"][sites.index]
    count = np.arange(1, len(sites) + 1)
    figure, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    ax.plot(
        count,
        sites["chance"].cumsum(),
        color="#f7931e",
        linewidth=2.5,
        label="Expected, the sum of the chances",
    )
    ax.step(
        count,
        (flow > 3).cumsum(),
        where="post",
        color="#15458f",
        linewidth=2,
        label="Real",
    )
    ax.set(
        xlabel="Number of sites drilled",
        ylabel="Boreholes above 3 m³/h",
        xlim=(0, len(sites)),
        ylim=(0, None),
    )
    ax.grid(color="0.9")
    ax.legend(loc="lower right")
    save(figure, "exploration_budget.png")


if __name__ == "__main__":
    draw_budget()
