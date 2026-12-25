"""Draw the figure of the page about maps. It needs the internet."""

from pathlib import Path

import matplotlib.pyplot as plt
from _look import dress

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"


def draw_maps():
    """The profiles of Tankesse, alone and on a satellite image."""
    stations = wx.datasets.load_tankesse()
    figure, axes = plt.subplots(
        1, 2, figsize=(13, 6.6), layout="constrained"
    )
    for ax, background in zip(axes, (None, "satellite"), strict=True):
        wx.plot_map(
            stations,
            color="resistivity",
            log=True,
            crs=32630,
            background=background,
            ax=ax,
        )
    axes[0].set_title("Without a background", loc="left")
    # Leave room for the credit, which is above the image.
    axes[1].set_title("On a satellite image", loc="left", pad=16)
    file = IMAGES / "user_guide" / "site_maps.png"
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    draw_maps()
