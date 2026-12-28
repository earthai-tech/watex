"""Draw the figures of the page about blocks and known zones."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"
CLAY = {"x": (95, 120), "depth": (4, 15)}


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / "user_guide" / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def draw_known_zone():
    """A clay on rock, without and with what a borehole found."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=32)
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(700)
    rho[mesh.box(**CLAY)] = 40
    line = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)
    rock = wx.KnownZone(700, x=(100, 115), depth=(15, 25))
    guided = wx.ERT(settings={"zones": [rock]})
    levels = [40, 60, 90, 130, 200, 300, 450, 650, 900]
    figure, axes = plt.subplots(
        3,
        1,
        figsize=(10, 10.5),
        layout="constrained",
        height_ratios=(1.15, 1, 1),
    )
    guided.plot_blocks(line, axes[0])
    for ax, title, ert in (
        (axes[1], "Without the borehole", wx.ERT()),
        (axes[2], "With the borehole", guided),
    ):
        ert.fit(line).plot(ax=ax, levels=levels, title=title)
        (left, right), (top, bottom) = CLAY["x"], CLAY["depth"]
        ax.plot(
            [left, right, right, left, left],
            [-top, -top, -bottom, -bottom, -top],
            "k--",
            lw=1.5,
        )
    save(figure, "ert_known_zone.png")


def make_hills():
    """A clay under small hills, and its section."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=32)
    x = plan.electrodes["x"]
    hills = 240 + 7 * np.sin(x / 26) + x / 20
    plan = plan.with_topography(
        pd.DataFrame({"x": x, "elevation": hills})
    )
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(700)
    rho[mesh.box(depth=(0, 5))] = 150
    rho[mesh.box(**CLAY)] = 40
    line = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)
    return wx.ERT().fit(line)


def draw_dots(ert):
    """The same section with the three kinds of points."""
    figure = plt.figure(figsize=(10, 11))
    styles = "res2dinv", "blocks", "measured"
    for i, style in enumerate(styles):
        with wx.option_context(section_dots=style):
            ert.plot(
                ax=figure.add_axes((0.07, 0.77 - 0.33 * i, 0.9, 0.2)),
                title=f'section_dots="{style}"',
            )
    save(figure, "ert_dots.png")


def draw_axes(ert):
    """The same section with the usual axes, and with fewer lines."""
    figure = plt.figure(figsize=(10, 7.4))
    with wx.option_context(section_distance="both"):
        ert.plot(
            ax=figure.add_axes((0.07, 0.66, 0.9, 0.29)),
            title='section_distance="both"',
        )
    with wx.option_context(section_ticks=True):
        ert.plot(
            ax=figure.add_axes((0.07, 0.14, 0.9, 0.29)),
            title="Usual distances, section_ticks=True",
        )
    save(figure, "ert_axes.png")


if __name__ == "__main__":
    draw_known_zone()
    hills = make_hills()
    draw_axes(hills)
    draw_dots(hills)
