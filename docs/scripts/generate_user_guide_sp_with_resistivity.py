"""Draw the figure of the page about SP and resistivity."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress

import watex as wx
from watex.forward import source_response

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / "user_guide" / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def draw_flows():
    """The zones with one resistivity, then with the section."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=48)
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(400)
    rho[mesh.box(depth=(0, 6))] = 40
    x = np.arange(0, 236, 5.0)
    response = source_response(mesh, rho, x)
    leaves = mesh.box(x=(67, 73), depth=(15, 21))
    arrives = mesh.box(x=(162, 168), depth=(15, 21))
    voltage = response[:, arrives].mean(axis=1)
    voltage = 0.3 * (voltage - response[:, leaves].mean(axis=1))
    noise = np.random.default_rng(0).normal(0, 1, x.size)
    line = pd.DataFrame({"station": x, "potential": voltage + noise})
    field = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)
    grounds = {
        "One resistivity, 400 ohm.m": 400,
        "ERT section": wx.ERT().fit(field),
    }
    figure, axes = plt.subplots(
        2, 1, figsize=(9, 8), layout="constrained"
    )
    for ax, (title, ground) in zip(axes, grounds.items(), strict=True):
        flow = wx.SPSection().fit(line, resistivity=ground)
        flow.plot("section", ax, title=title)
        ax.set_ylim(-60, 0)
    save(figure, "sp_with_ert.png")


if __name__ == "__main__":
    draw_flows()
