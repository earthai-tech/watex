"""Draw the figure of the page about the settings of sections."""

from pathlib import Path

import matplotlib.pyplot as plt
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


SETTINGS = {
    "Smooth, the default": {},
    'style="blocky"': {"style": "blocky"},
    "flatness=0.3": {"flatness": 0.3},
    "flatness=3": {"flatness": 3},
}


def draw_settings():
    """One line and four settings, with the same colors."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=32)
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(600)
    rho[mesh.box(depth=(0, 4))] = 120
    rho[mesh.box(x=(70, 85), depth=(4, 40))] = 60
    line = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)
    levels = [50, 75, 100, 150, 200, 300, 400, 600]
    figure, axes = plt.subplots(
        2, 2, figsize=(14, 6.5), layout="constrained"
    )
    for ax, (title, options) in zip(
        axes.flat, SETTINGS.items(), strict=True
    ):
        ert = wx.ERT(**options).fit(line)
        ert.plot(ax=ax, levels=levels, title=title)
    save(figure, "ert_four_settings.png")


if __name__ == "__main__":
    draw_settings()
