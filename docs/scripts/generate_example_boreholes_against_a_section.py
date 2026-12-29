"""Draw the figures of the page "Boreholes against a section"."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress
from matplotlib.patches import Patch, Rectangle

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


LINE = [(0, 0), (235, 0)]
TOPS = ([0, 40, 95, 140, 200, 235], [8, 9, 14, 21, 10, 9])


def describe(depth):
    """The four boreholes, with this depth of the granite in F3."""
    names = ["F1", "F2", "F3", "F4"]
    collars = pd.DataFrame(
        {
            "hole": names,
            "easting": [40, 95, 140, 200],
            "northing": 0,
            "elevation": 0,
            "length": 60,
        }
    )
    rows = []
    for name, top in zip(names, (9, 14, depth, 10), strict=True):
        rows += [(name, 0, top, "clay"), (name, top, 60, "granite")]
    rocks = pd.DataFrame(rows, columns=["hole", "from", "to", "rock"])
    return wx.Boreholes({"rocks": rocks}, collars)


def measure():
    """A line over granite with a deep place at 140 m."""
    plan = wx.make_survey("schlumberger", n_electrodes=48, spacing=5)
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(1500)
    for x in range(0, 235, 5):
        top = float(np.interp(x + 2.5, *TOPS))
        rho[mesh.box(x=(x, x + 5), depth=(0, top))] = 90
    return wx.Ground2D(mesh, rho).simulate(plan, random_state=0)


def find_tops(holes):
    """The granite of the boreholes, along the line."""
    return holes.find_top("granite", line=LINE, max_distance=5)


def make_section(ert, holes):
    """The boreholes as they were typed, over the section."""
    figure, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    ert.plot(ax=ax)
    colors = {"clay": "#d9c58b", "granite": "#e7b8ad"}
    for hole in find_tops(holes).itertuples():
        for top, bottom, rock in (
            (0, hole.rock_depth, "clay"),
            (hole.rock_depth, 38, "granite"),
        ):
            ax.add_patch(
                Rectangle(
                    (hole.x - 2.5, -bottom),
                    5,
                    bottom - top,
                    fc=colors[rock],
                    ec="black",
                    lw=1.2,
                )
            )
        ax.text(
            hole.x + 4, -5, hole.hole, weight="bold", color="white"
        )
    handles = [
        Patch(fc=c, ec="black", label=n) for n, c in colors.items()
    ]
    ax.legend(handles=handles, loc="lower right", frameon=False)
    save(figure, "examples/boreholes_section.png")


def make_check(tops, section, hidden):
    """The depth of the granite, in the holes and in the section."""
    figure, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    ax.plot(
        section["x"],
        section["depth"],
        color="#0b6e99",
        lw=2.2,
        label="Section alone",
    )
    ax.plot(
        hidden["x"],
        hidden["depth"],
        color="#d9730d",
        lw=2.2,
        label="Section with F1, F2 and F4",
    )
    ax.plot(
        tops["x"],
        tops["rock_depth"],
        "s",
        color="black",
        ms=9,
        label="Table of the boreholes",
    )
    for hole in tops.itertuples():
        ax.annotate(
            hole.hole,
            (hole.x, hole.rock_depth),
            (0, 10),
            textcoords="offset points",
            ha="center",
        )
    ax.set(
        xlim=(10, 225),
        ylim=(28, 0),
        xlabel="Distance (m)",
        ylabel="Depth of the granite (m)",
    )
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, loc="lower left")
    save(figure, "examples/boreholes_check.png")


def make_final(final, alone):
    """The granite after the correction, beside the truth."""
    figure, ax = plt.subplots(figsize=(9, 4.4), layout="constrained")
    ax.plot(*TOPS, "--", color="black", label="Simulated granite")
    for name, rock, color in (
        ("Section alone", alone, "#9db3bf"),
        ("Section and four boreholes", final, "#0b6e99"),
    ):
        ax.plot(
            rock["x"], rock["depth"], color=color, lw=2.2, label=name
        )
    ax.axvline(170, color="#b3261e", ls=":")
    ax.text(171.5, 2, "next borehole", color="#b3261e")
    ax.set(
        xlim=(10, 225),
        ylim=(28, 0),
        xlabel="Distance (m)",
        ylabel="Depth of the granite (m)",
    )
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, loc="lower left")
    save(figure, "examples/boreholes_final.png")


if __name__ == "__main__":
    typed = describe(12)
    fitted = wx.ERT(style="sharp", error="auto").fit(measure())
    make_section(fitted, typed)
    tops = find_tops(typed)
    others = tops.loc[tops["hole"] != "F3", ["x", "rock_depth"]]
    hidden = fitted.refine(others, rock=1500, reach=30)
    alone = fitted.find_rock()
    make_check(tops, alone, hidden.find_rock())
    final = fitted.refine(find_tops(describe(21)), rock=1500)
    make_final(final.find_rock(), alone)
