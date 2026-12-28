"""Draw the figures of the page about a strong rock at depth."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _look import dress

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"
LEVELS = [50, 80, 125, 200, 315, 500, 800, 1250, 2000, 3150, 5000]
SETTINGS = {
    "Usual settings": {},
    'error="auto"': {"error": "auto"},
    'style="sharp", error="auto"': {
        "style": "sharp",
        "error": "auto",
    },
}


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / "user_guide" / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def make_line(rock):
    """Laterite, weathered layer, and a rock with a deep part."""
    plan = wx.make_survey(
        "schlumberger",
        n_electrodes=48,
        spacing=10,
        separations=range(1, 13),
    )
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(rock)
    rho[mesh.box(depth=(0, 32))] = 150
    rho[mesh.box(depth=(0, 8))] = 1500
    rho[mesh.box(x=(280, 380), depth=(32, 48))] = 150
    ground = wx.Ground2D(mesh, rho)
    return ground.simulate(plan, noise=0.01, random_state=0)


def draw_rock(rock, name):
    """The same line with three settings."""
    line = make_line(rock)
    figure, axes = plt.subplots(
        3, 1, figsize=(11, 10), layout="constrained"
    )
    for ax, (title, options) in zip(
        axes, SETTINGS.items(), strict=True
    ):
        ert = wx.ERT(**options).fit(line)
        ert.plot(ax=ax, levels=LEVELS, title=title)
        x = np.array([0, 280, 280, 380, 380, 470])
        top = np.array([32, 32, 48, 48, 32, 32])
        ax.plot(x, -top, "--", color="black", lw=1.2)
    save(figure, name)


if __name__ == "__main__":
    draw_rock(4000, "ert_strong_rock.png")
    draw_rock(600, "ert_weak_rock.png")
