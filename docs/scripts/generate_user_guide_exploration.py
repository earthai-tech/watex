"""Draw the figure of the page about the choice of sites."""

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


if __name__ == "__main__":
    make_ranking()
