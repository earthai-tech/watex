"""Draw the figure of the page about vertical soundings."""

from pathlib import Path

import matplotlib.pyplot as plt

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / name
    file.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def make_sounding():
    """The SE4 sounding of Boundiali with three layers."""
    data = wx.datasets.load_boundiali(sounding="SE4")
    figure, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    wx.VerticalSounding(n_layers=3).fit(data).plot(ax)
    save(figure, "user_guide/sounding_boundiali_se4.png")


if __name__ == "__main__":
    make_sounding()
