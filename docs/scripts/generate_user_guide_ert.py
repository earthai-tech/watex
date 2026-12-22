"""Draw the figures of the page about resistivity sections."""

from pathlib import Path

import matplotlib.pyplot as plt

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / name
    file.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def simulate_line():
    """A fracture zone under a weathered layer."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=32, spacing=5)
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(600)
    rho[mesh.box(depth=(0, 4))] = 120
    rho[mesh.box(x=(70, 85), depth=(4, 40))] = 60
    ground = wx.Ground2D(mesh, rho)
    return ground, ground.simulate(plan, noise=0.03, random_state=0)


def make_section():
    """The true ground, then the views of the inversion."""
    ground, line = simulate_line()
    ert = wx.ERT().fit(line)
    figure, axes = plt.subplots(
        4, 1, figsize=(9, 12), layout="constrained"
    )
    ground.plot(axes[0])
    axes[0].set_title("The simulated ground")
    axes[0].set_xlim(0, 155)
    axes[0].set_ylim(-14, 1)
    ert.plot(["measured", "calculated", "section"], axes[1:])
    save(figure, "user_guide/ert_fracture_zone.png")


if __name__ == "__main__":
    make_section()
