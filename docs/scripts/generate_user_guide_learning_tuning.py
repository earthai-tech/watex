"""Draw the figure of "Learning: Tuning and storage of a model"."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from _look import dress
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.svm import SVC

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def make_tuning():
    """The score of each setting, and the gain in each area."""
    X, flow = wx.datasets.load_bagoue(return_X_y=True)
    wet = flow > 0
    X, y = X[wet], wx.flow_classes(flow[wet])
    model = wx.GroundwaterClassifier(
        SVC(),
        features=[
            "power",
            "magnitude",
            "shape",
            "type",
            "ohmic_area",
            "geology",
        ],
    )
    places = X[["easting", "northing"]]
    blocks = wx.SpatialBlockKFold(block_size=10_000)
    search = GridSearchCV(
        model,
        {
            "estimator__C": [0.1, 1, 10, 100],
            "estimator__gamma": [0.01, 0.1, 1],
        },
        scoring="balanced_accuracy",
        cv=blocks,
    ).fit(X, y, groups=places)
    table = pd.DataFrame(search.cv_results_).pivot(
        index="param_estimator__C",
        columns="param_estimator__gamma",
        values="mean_test_score",
    )
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(11, 4.2), layout="constrained"
    )
    image = left.imshow(table, cmap="Blues", vmin=0.3, vmax=0.8)
    for i, row in enumerate(table.to_numpy()):
        for j, score in enumerate(row):
            left.text(
                j,
                i,
                f"{score:.2f}",
                ha="center",
                va="center",
                color="white" if score > 0.6 else "black",
            )
    left.set_xticks(range(3), table.columns)
    left.set_yticks(range(4), table.index)
    left.set(xlabel="gamma", ylabel="C")
    figure.colorbar(image, ax=left, label="Balanced accuracy")

    usual = cross_val_score(
        model,
        X,
        y,
        cv=blocks,
        scoring="balanced_accuracy",
        groups=places,
    )
    best = [
        search.cv_results_[f"split{i}_test_score"][search.best_index_]
        for i in range(len(usual))
    ]
    for one, two in zip(usual, best, strict=True):
        right.plot([0, 1], [one, two], "o-", color="#15458f")
    right.axhline(1 / 3, color="gray", ls="--")
    right.text(0.5, 0.345, "simple guess", ha="center")
    right.set_xticks([0, 1], ["usual settings", "chosen settings"])
    right.set(
        xlim=(-0.4, 1.4), ylim=(0.3, 0.9), ylabel="Balanced accuracy"
    )
    right.grid(axis="y", alpha=0.3)
    save(figure, "user_guide/learning_tuning.png")


if __name__ == "__main__":
    make_tuning()
