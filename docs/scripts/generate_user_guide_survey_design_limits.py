"""Draw the figure of the page about the limit of a survey."""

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


def look(plan, top, noise):
    """Return what is left of the contrast of a target."""
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(800)
    rho[mesh.box(x=(70, 85), depth=(top, 40))] = 60
    ground = wx.Ground2D(mesh, rho)
    line = ground.simulate(plan, noise=noise, random_state=0)
    section = wx.ERT(error=noise).fit(line).section_
    deep = section["depth"].between(top, top + 8)
    zone = section["x"].between(70, 85)
    beside = section["x"].between(105, 130)
    rho = section["resistivity"]
    return rho[deep & zone].median() / rho[deep & beside].median()


def draw_limits():
    """The contrast against the depth, for three surveys."""
    wenner = wx.make_survey(
        "wenner", n_electrodes=32, dipoles=range(1, 11)
    )
    dipoles = wx.make_survey("dipole_dipole", n_electrodes=32)
    surveys = {
        "Wenner, 3% of noise": (wenner, 0.03, "#009e73"),
        "Dipole-dipole, 3%": (dipoles, 0.03, "#0072b2"),
        "Dipole-dipole, 10%": (dipoles, 0.1, "#d55e00"),
    }
    tops = [3, 8, 13, 18]
    figure, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    for name, (plan, noise, color) in surveys.items():
        left = [look(plan, top, noise) for top in tops]
        ax.plot(tops, left, "o-", color=color, label=name)
    ax.axhline(0.5, color="0.4", linestyle="--")
    ax.set(
        xlabel="Depth of the top of the zone (m)",
        ylabel="Zone / rock",
        ylim=(0, 1.05),
        xticks=tops,
    )
    ax.grid(color="0.9")
    ax.legend(loc="lower right")
    save(figure, "survey_limits.png")


if __name__ == "__main__":
    draw_limits()
