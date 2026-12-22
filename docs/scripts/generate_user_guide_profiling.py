"""Draw the figures of the page about resistivity profiling."""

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


def make_profiles():
    """The best station, then the best one far from a waste site."""
    line = wx.datasets.load_gbalo(line=3)
    figure, axes = plt.subplots(
        2, 1, figsize=(8, 7.5), sharex=True, layout="constrained"
    )
    wx.ResistivityProfiling().fit(line).plot(axes[0])
    wx.ResistivityProfiling(constraints={360: "waste site"}).fit(
        line
    ).plot(axes[1])
    save(figure, "user_guide/profiling_gbalo_constraint.png")


if __name__ == "__main__":
    make_profiles()
