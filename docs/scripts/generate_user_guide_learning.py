"""Draw the figures of the page about machine learning."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _look import dress
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import cross_val_predict

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / "user_guide" / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


FEATURES = [
    "power",
    "magnitude",
    "shape",
    "type",
    "ohmic_area",
    "geology",
]


def load():
    """The productive boreholes of Bagoue."""
    table, flow = wx.datasets.load_bagoue(return_X_y=True)
    return table[flow > 0], flow[flow > 0]


def draw_map_and_classes():
    """The squares of the test, and the errors of the model."""
    table, flow = load()
    known = wx.flow_classes(flow)
    places = table[["easting", "northing"]]
    blocks = wx.SpatialBlockKFold(block_size=10_000)
    seen = cross_val_predict(
        wx.GroundwaterClassifier(random_state=0),
        table,
        known,
        cv=blocks,
        groups=places,
    )
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(12, 5.4), layout="constrained"
    )
    colors = ["#0072b2", "#e69f00", "#009e73", "#cc79a7", "#555555"]
    parts = blocks.split(table, groups=places)
    for color, (_, test) in zip(colors, parts, strict=True):
        left.plot(
            *(places.iloc[test].to_numpy() / 1000).T, "o", color=color
        )
    left.set(xlabel="Easting (km)", ylabel="Northing (km)")
    left.set_aspect("equal")
    left.grid(color="0.9")
    names = np.unique(known)
    count = confusion_matrix(known, seen)
    right.imshow(count, cmap="Blues", vmax=1.6 * count.max())
    for row, column in np.ndindex(count.shape):
        right.text(
            column, row, count[row, column], ha="center", va="center"
        )
    right.set_xticks(range(len(names)), names)
    right.set_yticks(range(len(names)), names)
    right.set(xlabel="Predicted class", ylabel="Real class")
    save(figure, "learning_map_and_classes.png")


def score(table, known, names):
    """The score of these features in new areas."""
    scores = wx.validate_spatially(
        wx.GroundwaterClassifier("logistic", features=names),
        table,
        known,
        places=table[["easting", "northing"]],
        block_size=10_000,
    )
    return scores.loc["new areas"]


def draw_features():
    """What each feature brings, and the strongest one."""
    table, flow = load()
    known = wx.flow_classes(flow)
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(12, 4.8), layout="constrained"
    )
    full = score(table, known, FEATURES)["score"]
    for place, name in enumerate(FEATURES):
        rest = [one for one in FEATURES if one != name]
        value = score(table, known, rest)
        left.errorbar(
            value["score"],
            place,
            xerr=value["spread"],
            fmt="o",
            color="#15458f",
        )
    left.axvline(full, color="#d55e00", linestyle="--")
    left.set_yticks(
        range(len(FEATURES)), [f"without {n}" for n in FEATURES]
    )
    left.invert_yaxis()
    left.set_xlabel("Balanced accuracy in new areas")
    right.loglog(table["power"], flow, "o", color="0.5", alpha=0.5)
    right.set(xlabel="Power (m)", ylabel="Flow (m3/h)")
    right.grid(color="0.9")
    save(figure, "learning_features.png")


if __name__ == "__main__":
    draw_map_and_classes()
    draw_features()
