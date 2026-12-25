"""Draw the figure of the theory page about validation."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _look import dress
from sklearn.model_selection import KFold

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def make_blocks():
    """The groups of a random and of a spatial split."""
    X, _ = wx.datasets.load_bagoue(return_X_y=True)
    places = X[["easting", "northing"]] / 1000
    splits = {
        "Random groups": KFold(5, shuffle=True, random_state=0).split(
            X
        ),
        "Squares of 20 km": wx.SpatialBlockKFold(block_size=20).split(
            X, groups=places
        ),
    }
    figure, axes = plt.subplots(
        1, 2, figsize=(6.4, 5.8), sharey=True, layout="constrained"
    )
    for ax, (title, split) in zip(axes, splits.items(), strict=True):
        group = np.empty(len(X))
        for i, (_, test) in enumerate(split):
            group[test] = i
        ax.scatter(
            *places.to_numpy().T,
            c=group,
            cmap="Dark2",
            vmin=0,
            vmax=7,
            s=14,
        )
        ax.set(title=title, xlabel="Easting (km)", aspect="equal")
        ax.grid(color="0.93")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Northing (km)")
    save(figure, "theory/spatial_blocks_bagoue.png")


if __name__ == "__main__":
    make_blocks()
