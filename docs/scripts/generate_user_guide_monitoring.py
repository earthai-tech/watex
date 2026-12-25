"""Draw the figure of the page about surveys at several dates."""

import copy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _look import dress

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"


def simulate():
    """One line at three dates, while water enters the ground."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=32, spacing=5)
    mesh = wx.Mesh2D.from_survey(plan)
    dry = mesh.fill(300)
    dry[mesh.box(depth=(0, 3))] = 100
    lines = {}
    bottoms = {"March": 0, "May": 6, "July": 12}
    for seed, (date, bottom) in enumerate(bottoms.items()):
        ground = dry.copy()
        ground[mesh.box(x=(60, 80), depth=(0, bottom))] *= 0.6
        lines[date] = wx.Ground2D(mesh, ground).simulate(
            plan, noise=0.007, random_state=seed
        )
    return lines


def make_changes():
    """The change at each date."""
    lapse = wx.TimeLapse().fit(simulate())
    file = IMAGES / "user_guide" / "ert_changes.png"
    file.parent.mkdir(parents=True, exist_ok=True)
    figure = lapse.plot()
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def draw_together(lines):
    """The change from separate sections, and from TimeLapse."""
    same = np.random.default_rng(5).normal(
        0, 0.03, len(lines["March"].to_frame())
    )
    field = {
        date: line.with_data(
            resistance=line.to_frame()["resistance"] * np.exp(same)
        )
        for date, line in lines.items()
    }
    lapse = wx.TimeLapse().fit(field)
    first, last = (wx.ERT().fit(field[d]) for d in ("March", "July"))
    alone = copy.deepcopy(lapse)
    before, after = (e.section_["resistivity"] for e in (first, last))
    alone.changes_["July"] = 100 * (after / before - 1)
    figure, axes = plt.subplots(
        2, 1, figsize=(9, 7.5), layout="constrained"
    )
    levels = [-40, -30, -20, -10, -5, 5, 10, 20]
    for ax, model, name in (
        (axes[0], alone, "Two separate sections"),
        (axes[1], lapse, "TimeLapse"),
    ):
        model.plot("July", ax, levels=levels)
        ax.set_title(name, loc="right")
    save(figure, "timelapse_together.png")


def draw_history(lines):
    """The change of three depths at each date."""
    lapse = wx.TimeLapse().fit(lines)
    figure, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    for depth, truth, color in (
        ((0, 5), [0, -40, -40], "#15458f"),
        ((6, 12), [0, 0, -40], "#f7931e"),
        ((14, 20), [0, 0, 0], "#777777"),
    ):
        found = lapse.zone(x=(60, 80), depth=depth)["change"]
        name = f"{depth[0]} to {depth[1]} m"
        ax.plot(found.index, found, "o-", color=color, label=name)
        ax.plot(found.index, truth, "--", color=color)
    ax.set_ylabel("Change since March (%)")
    ax.grid(color="0.9")
    ax.legend()
    save(figure, "timelapse_history.png")


def save(figure, name):
    """Save a figure where the page looks for it."""
    dress(figure)
    figure.savefig(
        IMAGES / "user_guide" / name, dpi=150, bbox_inches="tight"
    )
    plt.close(figure)


if __name__ == "__main__":
    make_changes()
    draw_together(simulate())
    draw_history(simulate())
