"""Draw the figure of the page about the porosity of a section."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _look import dress

import watex as wx
from watex.petrophysics import ArchieModel

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / "user_guide" / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def draw_porosity():
    """The true porosity, and two that a section gives."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=32)
    mesh = wx.Mesh2D.from_survey(plan)
    porosity = mesh.fill(0.08)
    porosity[mesh.box(x=(60, 100), depth=(4, 18))] = 0.25
    rho = 1 / (porosity**1.9 / 40 + 0.002)
    ground = wx.Ground2D(mesh, rho)
    ert = wx.ERT().fit(ground.simulate(plan, random_state=0))
    samples = [0.08, 0.12, 0.16, 0.20, 0.25, 0.30]
    resistivity = [2446, 1100, 640, 384, 299, 206]
    law = ArchieModel().fit(samples, resistivity, 20)

    table = ert.section_
    x, depth = np.unique(table["x"]), np.unique(table["depth"])
    seen = 1 / table["resistivity"].to_numpy()
    pores = seen - 0.002
    clean = np.full(len(seen), np.nan)
    clean[pores > 0] = law.porosity(1 / pores[pores > 0], 40)
    zone = table["x"].between(60, 100)
    zone &= table["depth"].between(4, 18)
    views = {
        "True porosity": np.where(zone, 0.25, 0.08),
        "Archie's law alone": law.porosity(1 / seen, 40),
        "After the correction for the grains": clean,
    }
    figure, axes = plt.subplots(
        3, 1, figsize=(9, 8), sharex=True, layout="constrained"
    )
    for ax, (title, values) in zip(axes, views.items(), strict=True):
        shape = (len(depth), len(x))
        image = ax.pcolormesh(
            x,
            depth,
            100 * np.reshape(values, shape),
            cmap="YlGnBu",
            vmin=0,
            vmax=40,
            shading="nearest",
        )
        ax.set(ylim=(18, 0), xlim=(20, 135), ylabel="Depth (m)")
        ax.set_title(title, loc="left")
    axes[-1].set_xlabel("Distance (m)")
    figure.colorbar(image, ax=axes, label="Porosity (%)", shrink=0.6)
    save(figure, "petrophysics_section.png")


if __name__ == "__main__":
    draw_porosity()
