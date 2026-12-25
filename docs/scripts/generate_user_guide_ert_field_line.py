"""Draw the figures of the page about field files of sections."""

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


def draw_hill():
    """The same line, without and with its topography."""
    x = np.arange(0, 156, 5)
    top = 100 + 12 * np.exp(-(((x - 75) / 22) ** 2))
    hill = pd.DataFrame({"x": x, "elevation": top})
    plan = wx.make_survey("dipole_dipole", n_electrodes=32)
    plan = wx.ElectricalSurvey(plan.to_frame(), topography=hill)
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(300)
    rho[mesh.box(depth=(0, 3))] = 100
    line = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)
    field = line.to_frame()[["a", "b", "m", "n", "resistance"]]
    levels = [75, 100, 125, 150, 200, 250, 300, 350, 400, 500]
    figure, axes = plt.subplots(
        2, 1, figsize=(9, 6.5), layout="constrained"
    )
    for ax, topography, title in zip(
        axes,
        (None, hill),
        ("Without the hill", "With it"),
        strict=True,
    ):
        ert = wx.ERT().fit(field, topography=topography)
        ert.plot(ax=ax, levels=levels, title=title)
    save(figure, "ert_with_and_without_topography.png")


def draw_bad_electrode():
    """The misfit, then the section before and after the cleaning."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=32)
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(600)
    rho[mesh.box(depth=(0, 4))] = 120
    rho[mesh.box(x=(70, 85), depth=(4, 40))] = 60
    line = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)
    field = line.to_frame()[["a", "b", "m", "n", "resistance"]]
    bad = (field[["a", "b", "m", "n"]] == 60).any(axis=1)
    spoiled = np.random.default_rng(1).uniform(1.5, 4, bad.sum())
    field.loc[bad, "resistance"] *= spoiled
    levels = [50, 75, 100, 150, 200, 300, 400, 600]
    figure, axes = plt.subplots(
        3, 1, figsize=(9, 9.5), layout="constrained"
    )
    wx.ERT().fit(field).plot("misfit", axes[0], title="Misfit")
    wx.ERT(robust=False).fit(field).plot(
        ax=axes[1], levels=levels, title="With the bad electrode"
    )
    wx.ERT().fit(field[~bad]).plot(
        ax=axes[2], levels=levels, title="Without it"
    )
    save(figure, "ert_bad_electrode.png")


if __name__ == "__main__":
    draw_hill()
    draw_bad_electrode()
