"""Draw the figures of the page about MADF, and test the method.

``python generate_user_guide_madf.py test`` also prints the table of
the page: how well each choice finds the leaks of ten landfills.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from matplotlib.patches import Rectangle
from sklearn.metrics import roc_auc_score

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"
LEAK = {"x": (105, 150), "depth": (13.5, 28)}
CHOICES = {
    "usual settings": {},
    "target low": {"target": "low"},
    "source measured": {"source": "measured"},
    "background line": {"background": "line"},
    "contrast 1": {"contrast": 1},
    "tune 10": {"tune": 10},
}


HILL = pd.DataFrame(
    {
        "x": [0, 60, 100, 160, 235],
        "elevation": [100, 104, 118, 118, 98],
    }
)


def landfill(leak=True, seed=1, hill=None):
    """Waste on a membrane, above a rock, with leachate under it."""
    plan = wx.make_survey(
        "wenner", n_electrodes=48, spacing=5, dipoles=range(1, 15)
    )
    if hill is not None:
        plan = plan.with_topography(hill)
    mesh = wx.Mesh2D.from_survey(plan)
    ground = mesh.fill(300)
    ground[mesh.box(depth=(0, 12))] = 30
    ground[mesh.box(depth=(12, 13.5))] = 3000
    if leak:
        ground[mesh.box(x=(120, 126), depth=(11, 14))] = 8
        ground[mesh.box(**LEAK)] = 8
    return wx.Ground2D(mesh, ground).simulate(plan, random_state=seed)


def show_leak(ax):
    """Draw the true place of the leachate."""
    (left, right), (top, bottom) = LEAK["x"], LEAK["depth"]
    ax.add_patch(
        Rectangle(
            (left, -bottom),
            right - left,
            bottom - top,
            fill=False,
            edgecolor="white",
            linewidth=1.8,
            linestyle="--",
            zorder=6,
        )
    )


def save(figure, name):
    figure.savefig(
        IMAGES / "user_guide" / name, dpi=130, bbox_inches="tight"
    )
    plt.close(figure)


def test_one(seed):
    """Return the area under the ROC curve of each choice."""
    random = np.random.default_rng(seed)
    plan = wx.make_survey(
        "wenner", n_electrodes=60, spacing=5, dipoles=range(1, 17)
    )
    mesh = wx.Mesh2D.from_survey(plan)
    ground = mesh.fill(300.0)
    base = random.uniform(8, 15)
    left, wide = random.uniform(80, 210), random.uniform(15, 45)
    high, leachate = random.uniform(8, 20), random.uniform(4, 15)
    ground[mesh.box(depth=(0, base))] = random.uniform(15, 50)
    ground[mesh.box(depth=(base, base + 1.5))] = 3000
    x, depth = (left, left + wide), (base, base + high)
    ground[mesh.box(x=x, depth=depth)] = leachate
    line = wx.Ground2D(mesh, ground).simulate(plan, random_state=seed)
    ert = wx.ERT().fit(line)

    def area(table, score):
        real = table["x"].between(*x) & table["depth"].between(*depth)
        return roc_auc_score(real, score)

    found = {}
    for name, options in CHOICES.items():
        madf = wx.MADF(**options, random_state=0).fit(ert)
        found[name] = area(madf.table_, madf.table_["score"])
    table = madf.table_
    found["ratio alone"] = area(table, -table["ratio"])
    return found


if __name__ == "__main__":
    ert = wx.ERT().fit(landfill())
    madf = wx.MADF(target="low", random_state=0).fit(ert)
    figure = madf.plot("all")
    show_leak(figure.axes[0])
    show_leak(figure.axes[1])
    save(figure, "madf_landfill.png")
    both = wx.MADF(random_state=0).fit(ert)
    save(both.plot("detectors"), "madf_detectors.png")

    clean = wx.ERT().fit(landfill(leak=False, seed=2))
    usual = wx.MADF(target="low", random_state=0).fit(clean)
    figure, axes = plt.subplots(
        2, figsize=(10, 7.4), gridspec_kw={"hspace": 0.95}
    )
    usual.plot(ax=axes[0], title="Line beside the landfill")
    usual.plot(ax=axes[1], data=ert, title="Line on the landfill")
    show_leak(axes[1])
    save(figure, "madf_predict.png")

    slope = wx.ERT().fit(landfill(hill=HILL))
    madf = wx.MADF(target="low", random_state=0).fit(slope)
    print(madf.zones_.round(1).to_string())
    save(madf.plot("all"), "madf_hill.png")

    if "test" in sys.argv:
        rows = Parallel(-1)(delayed(test_one)(i) for i in range(10))
        table = pd.DataFrame(rows).agg(["mean", "min"]).T
        print(table.round(2).to_string())
