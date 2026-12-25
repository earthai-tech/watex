"""Draw the figures of the page about the reading of a sounding."""

from pathlib import Path

import matplotlib.pyplot as plt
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


def draw_spike(data):
    """One bad reading, without and with the option robust."""
    field = data.copy()
    field.loc[20, "resistivity"] *= 2.5
    figure, axes = plt.subplots(
        1, 2, figsize=(13, 5.2), layout="constrained"
    )
    for ax, robust in zip(axes, (False, True), strict=True):
        wx.VerticalSounding(robust=robust).fit(field).plot(ax)
        ax.set_title(f"robust={robust}", loc="left")
    save(figure, "sounding_spike.png")


if __name__ == "__main__":
    sounding = wx.datasets.load_boundiali(sounding="SE4")
    draw_spike(sounding)
    ves = wx.VerticalSounding(n_layers="auto").fit(sounding)
    kinds = ["model", "smooth", "conductance"]
    save(ves.plot(kind=kinds), "sounding_models.png")
    save(ves.interpret().plot(), "sounding_ground.png")
