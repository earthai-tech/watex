"""Draw the figures of the page "Volume of water in a valley"."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress
from matplotlib.patches import Rectangle

import watex as wx
from watex.petrophysics import archie

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def simulate_valley():
    """The section of the valley, with the area of each block."""
    x = np.arange(0, 200, 5)
    slope = np.clip(abs(x - 100) - 40, 0, None) / 60
    hills = pd.DataFrame({"x": x, "elevation": 12 * slope**1.5})
    plan = wx.make_survey("dipole_dipole", n_electrodes=40)
    plan = plan.with_topography(hills)
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(1500)
    rho[mesh.box(x=(60, 140), depth=(0, 4))] = 700
    wet = float(archie(0.25, 20, cementation=1.5))
    rho[mesh.box(x=(60, 140), depth=(4, 16))] = wet
    line = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)
    ert = wx.ERT(style="blocky").fit(line)
    section = ert.section_.copy()
    depths = section["depth"].unique()
    edges = [0.0]
    for middle in depths:
        edges.append(2 * middle - edges[-1])
    height = dict(zip(depths, np.diff(edges), strict=True))
    section["area"] = 2.5 * section["depth"].map(height)
    return ert, section, hills


def pump_volumes(section, limits, part):
    """The water of 800 m of valley, for each limit of the sand."""
    volumes = []
    for limit in limits:
        inside = section["resistivity"] < limit
        inside &= section["depth"] > 4
        volumes.append(800 * section["area"][inside].sum() * part)
    return np.array(volumes)


def make_valley():
    """The section of the valley and the volumes that follow."""
    ert, section, _ = simulate_valley()

    figure, (left, right) = plt.subplots(
        1,
        2,
        figsize=(13, 4.4),
        layout="constrained",
        width_ratios=[1.9, 1],
    )
    ert.plot(ax=left)
    box = Rectangle(
        (60, -16), 80, 12, fill=False, ls="--", lw=1.8, ec="black"
    )
    left.add_patch(box)
    limits = np.array([300, 400, 500, 600])
    colors = ("#9ecbe0", "#3d94ba", "#0b4f6c")
    for part, color in zip((0.10, 0.17, 0.25), colors, strict=True):
        right.plot(
            limits,
            pump_volumes(section, limits, part) / 1000,
            "o-",
            color=color,
            label=f"{part:.0%} drainable",
        )
    right.set(
        xlabel="Limit of the wet sand (ohm.m)",
        ylabel="Water that can be pumped (1000 m³)",
        ylim=(0, None),
        xticks=limits,
    )
    right.legend(frameon=False)
    right.grid(alpha=0.3)
    save(figure, "examples/valley_volume.png")


def make_porosity():
    """The porosity of each block of the wet sand."""
    _, section, _ = simulate_valley()
    wet = (section["resistivity"] < 500) & (section["depth"] > 4)
    section["porosity"] = 100 * (
        20 / section["resistivity"].where(wet)
    ) ** (1 / 1.5)
    grid = section.pivot(index="depth", columns="x", values="porosity")
    figure, ax = plt.subplots(figsize=(10, 3.8), layout="constrained")
    image = ax.pcolormesh(
        grid.columns, grid.index, grid, cmap="YlGnBu", vmin=0, vmax=35
    )
    box = Rectangle((60, 4), 80, 12, fill=False, ls="--", lw=1.8)
    ax.add_patch(box)
    ax.set(
        xlim=(40, 160),
        ylim=(24, 0),
        xlabel="Distance (m)",
        ylabel="Depth (m)",
    )
    figure.colorbar(image, label="Porosity (%)")
    save(figure, "examples/valley_porosity.png")


def make_gardens():
    """The gardens that the water can keep for one dry season."""
    _, section, _ = simulate_valley()
    limits = (300, 400, 500, 600)
    volumes = np.concatenate(
        [pump_volumes(section, limits, p) for p in (0.10, 0.17, 0.25)]
    )
    hectares = np.percentile(volumes, [0, 50, 100]) / 7500
    figure, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
    ax.barh(
        ["Low", "Middle", "High"],
        hectares,
        color=("#0b4f6c", "#3d94ba", "#9ecbe0"),
    )
    for i, value in enumerate(hectares):
        ax.text(value + 0.3, i, f"{value:.0f} ha", va="center")
    ax.invert_yaxis()
    ax.set(xlabel="Gardens for 150 dry days (hectares)", xlim=(0, 31))
    save(figure, "examples/valley_gardens.png")


if __name__ == "__main__":
    make_valley()
    make_porosity()
    make_gardens()
