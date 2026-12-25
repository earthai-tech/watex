"""Draw the figure of the page about uncertainty."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _look import dress

import watex as wx
from watex.uncertainty import ConformalRegressor

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / "user_guide" / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


FEATURES = ["power", "magnitude", "shape", "type", "geology"]


def find_intervals():
    """Predict every borehole from the others, far from it."""
    table, flow = wx.datasets.load_bagoue(return_X_y=True)
    flow = np.asarray(flow)
    places = table[["easting", "northing"]].to_numpy()
    blocks = wx.SpatialBlockKFold(block_size=20_000)
    found = np.empty((len(flow), 3))
    for train, test in blocks.split(table, groups=places):
        model = ConformalRegressor(
            wx.GroundwaterRegressor(features=FEATURES, random_state=0),
            cv=blocks,
        )
        model.fit(table.iloc[train], flow[train], groups=places[train])
        found[test] = model.predict_interval(table.iloc[test])
    chosen = np.random.default_rng(0).choice(
        len(flow), 40, replace=False
    )
    return flow, found, chosen[np.argsort(found[chosen, 0])]


def draw_intervals():
    """Intervals of hidden boreholes, and how the errors grow."""
    flow, found, chosen = find_intervals()
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(13, 5), layout="constrained"
    )
    for place, row in enumerate(chosen):
        _, low, high = found[row]
        good = low <= flow[row] <= high
        color = "#15458f" if good else "#f7931e"
        left.plot([place, place], [low, high], color=color, lw=4)
    left.plot(flow[chosen], "o", color="black", label="Real flow")
    left.set(
        xlabel="Boreholes, in the order of their prediction",
        ylabel="Flow (m3/h)",
    )
    left.legend()
    right.plot(found[:, 0], flow - found[:, 0], "o", color="0.6")
    order = np.argsort(found[:, 0])
    for column in (1, 2):
        right.plot(
            found[order, 0],
            (found[:, column] - found[:, 0])[order],
            ".",
            color="#15458f",
            markersize=3,
        )
    right.axhline(0, color="0.3")
    right.set(
        xlabel="Predicted flow (m3/h)",
        ylabel="Real minus predicted (m3/h)",
    )
    save(figure, "uncertainty_intervals.png")


if __name__ == "__main__":
    draw_intervals()
