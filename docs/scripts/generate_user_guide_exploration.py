"""Draw the figure of the page about the choice of sites."""

from pathlib import Path

import matplotlib.pyplot as plt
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


def make_ranking():
    """The best sites among 50 that the model never saw."""
    known = wx.datasets.load_bagoue()
    known = known[known["flow"] > 0]
    learn = known.sample(320, random_state=0)
    new = known.drop(learn.index).drop(columns="flow")
    study = wx.GroundwaterExploration(
        features=["power", "magnitude", "shape", "type", "geology"],
        random_state=0,
    ).fit(learn)
    figure, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    study.plot(study.predict(new), ax, n_sites=15)
    save(figure, "user_guide/exploration_bagoue_ranking.png")


def learn():
    """The study of the page, and its 50 sites."""
    known = wx.datasets.load_bagoue()
    known = known[known["flow"] > 0]
    learned = known.sample(320, random_state=0)
    study = wx.GroundwaterExploration(
        features=["power", "magnitude", "shape", "type", "geology"],
        random_state=0,
    ).fit(learned)
    new = known.drop(learned.index).drop(columns="flow")
    return learned, study, study.predict(new)


def make_quality(study):
    """Known flows against the predictions."""
    figure, ax = plt.subplots(figsize=(6.5, 6), layout="constrained")
    study.plot(ax=ax)
    save(figure, "user_guide/exploration_quality.png")


def make_map(learned, sites):
    """The sites, colored by their chance."""
    figure, ax = plt.subplots(figsize=(7, 8), layout="constrained")
    ax.plot(
        learned["easting"] / 1000,
        learned["northing"] / 1000,
        ".",
        color="0.75",
    )
    drawn = ax.scatter(
        sites["easting"] / 1000,
        sites["northing"] / 1000,
        c=sites["chance"],
        s=70,
        cmap="viridis",
        edgecolors="black",
        vmin=0,
        vmax=1,
    )
    for _, site in sites.head(10).iterrows():
        ax.annotate(
            int(site["rank"]),
            (site["easting"] / 1000, site["northing"] / 1000),
            xytext=(6, 6),
            textcoords="offset points",
            fontweight="bold",
        )
    ax.set(xlabel="Easting (km)", ylabel="Northing (km)")
    ax.set_aspect("equal")
    ax.grid(color="0.9")
    figure.colorbar(drawn, label="Chance to pass 1 m3/h", shrink=0.6)
    save(figure, "user_guide/exploration_map.png")


if __name__ == "__main__":
    make_ranking()
    learned, study, sites = learn()
    make_quality(study)
    make_map(learned, sites)
