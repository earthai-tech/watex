"""Draw the figure of the page about what each survey teaches."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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


PROFILE = ["power", "magnitude", "shape", "type", "sfi"]
SURVEYS = {
    "Geology": ["geology"],
    "Sounding": ["ohmic_area"],
    "Profile": PROFILE,
    "Profile, sounding": [*PROFILE, "ohmic_area"],
    "All": [*PROFILE, "ohmic_area", "geology"],
}


def score(features, table, classes):
    """Return the score in new areas, and its spread."""
    model = wx.GroundwaterClassifier(features=features, random_state=0)
    result = wx.validate_spatially(
        model,
        table,
        classes,
        places=table[["easting", "northing"]],
        block_size=10_000,
    )
    return result.loc["new areas"]


def draw_scores():
    """The score of each survey, then of each number of boreholes."""
    table, flow = wx.datasets.load_bagoue(return_X_y=True)
    table, flow = table[flow > 0], flow[flow > 0]
    classes = wx.flow_classes(flow)
    classes = pd.Series(np.asarray(classes), index=table.index)
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(11, 4.4), layout="constrained"
    )
    found = [score(f, table, classes) for f in SURVEYS.values()]
    left.barh(
        list(SURVEYS),
        [one["score"] for one in found],
        xerr=[one["spread"] for one in found],
        color="#15458f",
        ecolor="#f7931e",
        capsize=4,
    )
    left.invert_yaxis()
    left.axvline(1 / 3, color="0.4", linestyle="--")
    left.set(xlabel="Score in new areas", xlim=(0, 1))
    counts = [40, 80, 160, 320]
    for seed in range(3):
        line = []
        for count in counts:
            some = table.sample(count, random_state=seed)
            one = score(None, some, classes[some.index])
            line.append(one["score"])
        right.plot(counts, line, "o", color="#15458f")
    right.axhline(1 / 3, color="0.4", linestyle="--")
    right.set(
        xscale="log",
        xlabel="Number of boreholes",
        ylabel="Score in new areas",
        ylim=(0, 1),
    )
    right.set_xticks(counts, map(str, counts))
    right.minorticks_off()
    right.grid(color="0.9")
    save(figure, "learning_surveys.png")


if __name__ == "__main__":
    draw_scores()
