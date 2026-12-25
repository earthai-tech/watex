"""Draw the figures of the example "Where are the best sites?"."""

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


def make_check():
    """The expected flows against the measured ones."""
    _, table = rank_sites()
    x, y = table["flow"], table["measured"]
    slope, shift = np.polyfit(x, y, 1)
    r2 = np.corrcoef(x, y)[0, 1] ** 2
    ends = np.array([0, x.max() * 1.05])
    figure, ax = plt.subplots(figsize=(6.6, 5.6), layout="constrained")
    ax.plot(ends, ends, "--", color="0.6", label="Exact forecast")
    ax.plot(
        ends,
        slope * ends + shift,
        color="#1a9e77",
        label=f"y = {slope:.2f}x {shift:+.2f}, R² = {r2:.2f}",
    )
    ax.scatter(x, y, color="#257de0", edgecolor="white", s=55)
    ax.set(
        xlabel="Expected flow (m3/h)",
        ylabel="Measured flow (m3/h)",
        xlim=(0, None),
        ylim=(0, None),
    )
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    save(figure, "examples/bagoue_check.png")


def make_gain():
    """The water found with each new borehole."""
    _, table = rank_sites()
    holes = np.arange(1, len(table) + 1)
    flows = table["measured"]
    figure, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    ax.plot(
        holes,
        flows.cumsum(),
        color="#257de0",
        lw=2.4,
        label="In the order of the ranking",
    )
    ax.plot(
        holes,
        flows.mean() * holes,
        "--",
        color="0.45",
        label="In any order, on average",
    )
    first = flows.head(10).sum()
    ax.plot(10, first, "o", color="#f47230", ms=9)
    ax.annotate(
        f"10 boreholes, {first:.0f} m3/h",
        (10, first),
        xytext=(12, -14),
        textcoords="offset points",
    )
    ax.set(
        xlabel="Boreholes drilled",
        ylabel="Total measured flow (m3/h)",
        xlim=(0, 50),
        ylim=(0, None),
    )
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, loc="lower right")
    save(figure, "examples/bagoue_gain.png")


if __name__ == "__main__":
    make_map()
    make_check()
    make_gain()
