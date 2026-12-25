"""Draw the figure of the page about the permeability."""

import warnings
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


NAMES = np.array(["K1", "K2", "K3"])
ROCK = np.repeat([0, 1, 2], 50)


def compare(distance, seed):
    """Right answers with MXS and with a simple model."""
    rng = np.random.default_rng(seed)
    logs = rng.normal(size=(150, 2))
    logs += distance * np.c_[ROCK, ROCK % 2]
    rows = np.concatenate(
        [s + rng.choice(50, 4, replace=False) for s in (0, 50, 100)]
    )
    known = np.full(150, None, dtype=object)
    known[rows] = NAMES[ROCK[rows]]
    mixed = wx.MXS(random_state=0).fit(logs, known)
    alone = wx.GroundwaterClassifier(random_state=0)
    alone.fit(logs[rows], known[rows].astype(str))
    return [
        np.mean(one.predict(logs) == NAMES[ROCK])
        for one in (mixed, alone)
    ]


def draw_groups():
    """The groups of Hongliu, and when the strategy helps."""
    logs, k = wx.datasets.load_hongliu(return_X_y=True)
    model = wx.MXS(random_state=0)
    model.fit(logs, wx.permeability_classes(k))
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(12, 4.8), layout="constrained"
    )
    count = model.counts_
    left.imshow(count, cmap="Blues", vmax=1.6 * count.max().max())
    for row, column in np.ndindex(count.shape):
        left.text(
            column,
            row,
            count.iloc[row, column],
            ha="center",
            va="center",
        )
    left.set_xticks(range(3), [f"group {n}" for n in count.columns])
    left.set_yticks(range(3), count.index)
    distances = [0.5, 1, 1.5, 2, 3, 4, 6]
    scores = np.array(
        [
            np.mean([compare(d, seed) for seed in range(10)], axis=0)
            for d in distances
        ]
    )
    right.plot(
        distances, scores[:, 0], "o-", color="#15458f", label="MXS"
    )
    right.plot(
        distances,
        scores[:, 1],
        "o--",
        color="#f7931e",
        label="Measured layers only",
    )
    right.axhline(1 / 3, color="0.5", linestyle=":")
    right.text(6, 0.345, "guess", ha="right", color="0.4")
    right.set(
        xlabel="Distance between the rocks (scatter of one rock)",
        ylabel="Part of right answers",
        ylim=(0.3, 1.02),
    )
    right.legend(loc="center right")
    save(figure, "permeability_groups.png")


if __name__ == "__main__":
    # MXS warns when the groups do not agree with K.
    warnings.simplefilter("ignore")
    draw_groups()
