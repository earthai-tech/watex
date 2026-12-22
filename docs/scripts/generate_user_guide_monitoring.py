"""Draw the figure of the page about surveys at several dates."""

from pathlib import Path

import matplotlib.pyplot as plt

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
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    make_changes()
