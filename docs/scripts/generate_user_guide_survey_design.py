"""Draw the figure of the page about survey design."""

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


def make_comparison():
    """The same fracture zone seen with two arrays."""
    figure, axes = plt.subplots(
        3, 1, figsize=(9, 10), layout="constrained"
    )
    arrays = {"wenner": range(1, 10), "dipole_dipole": (1, 2, 3)}
    for ax, (array, dipoles) in zip(
        axes[1:], arrays.items(), strict=True
    ):
        plan = wx.make_survey(
            array, n_electrodes=32, spacing=5, dipoles=dipoles
        )
        mesh = wx.Mesh2D.from_survey(plan)
        rho = mesh.fill(800)
        rho[mesh.box(x=(75, 85), depth=(3, 40))] = 60
        ground = wx.Ground2D(mesh, rho)
        ert = wx.ERT().fit(ground.simulate(plan, random_state=0))
        ert.plot("section", ax, title=array.replace("_", "-"))
        ax.set_xlim(0, 155)
    ground.plot(axes[0])
    axes[0].set_title("The simulated ground")
    axes[0].set_xlim(0, 155)
    axes[0].set_ylim(-14, 1)
    save(figure, "user_guide/survey_design_two_arrays.png")


if __name__ == "__main__":
    make_comparison()
