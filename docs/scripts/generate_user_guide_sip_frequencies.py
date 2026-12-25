"""Draw the figure of the page about the choice of frequencies."""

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


CHOICES = {
    "Narrow": [0.1, 0.2, 0.5, 1],
    "High": [1, 3, 10, 30, 100],
    "Wide": [0.05, 0.15, 0.5, 1.5, 5, 15, 50, 100],
}


def draw_bands():
    """The spectra of two zones with three choices."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=24)
    mesh = wx.Mesh2D.from_survey(plan)
    left = mesh.box(x=(25, 45), depth=(3, 12))
    right = mesh.box(x=(70, 90), depth=(3, 12))
    m, time = mesh.fill(0.02), mesh.fill(0.1)
    m[left | right] = 0.25
    time[left], time[right] = 1, 0.03
    ground = wx.SpectralGround2D(mesh, 100, m, time)
    figure, axes = plt.subplots(
        2,
        3,
        figsize=(13, 7),
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    for column, (name, f) in zip(axes.T, CHOICES.items(), strict=True):
        sip = wx.SIP().fit(ground.simulate(plan, f, random_state=0))
        for ax, x in zip(column, (35, 80), strict=True):
            sip.plot_spectrum(x=x, depth=7, ax=ax)
            ax.set_title(f"{name}, x = {x} m", loc="left")
            ax.set_ylim(0, 90)
            ax.get_legend().remove()
            ax.label_outer()
    save(figure, "sip_three_bands.png")


if __name__ == "__main__":
    draw_bands()
