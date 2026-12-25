"""Draw the figure of the example "Where are the best sites?"."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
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


def rank_sites():
    """Rank fifty boreholes that the model did not see."""
    known = wx.datasets.load_bagoue()
    known = known[known["flow"] > 0]
    learn = known.sample(320, random_state=0)
    hidden = known.drop(learn.index)
    study = wx.GroundwaterExploration(
        features=["power", "magnitude", "shape", "type", "geology"],
        minimum_flow=1.0,
        random_state=0,
    ).fit(learn)
    sites = study.predict(hidden.drop(columns="flow"))
    places = hidden.set_index("borehole")
    places = places[["easting", "northing", "flow"]]
    places = places.rename(columns={"flow": "measured"})
    return learn, sites[["flow", "low", "high"]].join(places)


def make_map():
    """A map beside the ten best sites."""
    learn, table = rank_sites()
    figure, (left, right) = plt.subplots(
        1,
        2,
        figsize=(12, 7.4),
        width_ratios=[1, 1.15],
        layout="constrained",
    )
    left.scatter(
        learn["easting"] / 1000,
        learn["northing"] / 1000,
        s=14,
        color="0.78",
        label="Known boreholes",
    )
    # The best sites are drawn last, over the others.
    last = table[::-1]
    points = left.scatter(
        last["easting"] / 1000,
        last["northing"] / 1000,
        c=last["flow"],
        s=70,
        cmap="viridis_r",
        edgecolor="black",
        linewidth=0.8,
        label="New sites",
    )
    figure.colorbar(
        points, ax=left, label="Expected flow (m3/h)", shrink=0.6
    )
    left.set_aspect("equal")
    left.set(xlabel="Easting (km)", ylabel="Northing (km)")
    left.set_title("Fifty new sites in Bagoue", loc="left")
    left.legend(
        loc="upper left",
        bbox_to_anchor=(0, -0.1),
        ncols=2,
        frameon=False,
    )
    best = table.head(10)
    y = np.arange(len(best))
    right.hlines(y, best["low"], best["high"], color="#a9c9ef", lw=9)
    right.plot(
        best["flow"], y, "o", color="#15458f", label="Expected flow"
    )
    right.plot(
        best["measured"],
        y,
        "x",
        color="#f47230",
        markeredgewidth=2.5,
        markersize=9,
        label="Measured flow",
    )
    right.set_yticks(y, best.index)
    right.invert_yaxis()
    right.set_xlabel("Flow (m3/h)")
    right.set_title("The ten best sites", loc="left")
    right.spines[["top", "right"]].set_visible(False)
    right.legend(loc="lower right", frameon=False)
    save(figure, "examples/bagoue_map.png")


if __name__ == "__main__":
    make_map()
