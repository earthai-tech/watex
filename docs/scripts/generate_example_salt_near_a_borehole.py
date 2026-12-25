"""Draw the figure of the page "Salt water near a borehole"."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _look import dress

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def simulate_years():
    """Four lines over a salt front that moves by 20 m a year."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=40)
    mesh = wx.Mesh2D.from_survey(plan)
    lines = {}
    fronts = {2023: 40, 2024: 60, 2025: 80, 2026: 100}
    for seed, (year, front) in enumerate(fronts.items()):
        rho = mesh.fill(30)
        rho[mesh.box(depth=(0, 20))] = 80
        rho[mesh.box(depth=(0, 4))] = 250
        rho[mesh.box(x=(0, front), depth=(8, 20))] = 12
        lines[str(year)] = wx.Ground2D(mesh, rho).simulate(
            plan, noise=0.007, random_state=seed
        )
    return lines


def make_front():
    """The change in two years, and the arrival of the salt."""
    lapse = wx.TimeLapse().fit(simulate_years())
    changes = lapse.changes_
    deep = changes["depth"].between(9, 18)
    names = ["2024", "2025", "2026"]
    along = changes[deep].groupby("x")[names].median()
    front = [along.index[along[y] < -50].max() for y in names]
    years = np.array([int(y) for y in names])
    speed, start = np.polyfit(years, front, 1)
    arrival = (150 - start) / speed

    figure, axes = plt.subplot_mosaic(
        [["2024", "time"], ["2026", "time"]],
        figsize=(12, 5.6),
        layout="constrained",
        width_ratios=[1.6, 1],
    )
    for name in ("2024", "2026"):
        ax = axes[name]
        grid = changes.pivot(index="depth", columns="x", values=name)
        image = ax.pcolormesh(
            grid.columns,
            grid.index,
            grid,
            cmap="RdBu",
            vmin=-90,
            vmax=90,
        )
        ax.axvline(150, color="black", lw=2)
        ax.annotate(
            "borehole",
            (150, 27),
            xytext=(5, 0),
            textcoords="offset points",
        )
        ax.set(
            ylim=(30, 0),
            title=f"Change from 2023 to {name}",
            ylabel="Depth (m)",
        )
    axes["2026"].set_xlabel("Distance (m)")
    figure.colorbar(
        image,
        ax=[axes["2024"], axes["2026"]],
        label="Change of the resistivity (%)",
        location="bottom",
        shrink=0.6,
    )
    ax = axes["time"]
    later = np.array([2023.6, arrival])
    ax.plot(later, start + speed * later, "--", color="#d9730d")
    ax.plot(years, front, "o", color="#15458f", ms=9)
    ax.axhline(150, color="black", lw=2)
    ax.text(2023.7, 152, "borehole", va="bottom")
    ax.plot(arrival, 150, "X", color="#d9730d", ms=12)
    ax.annotate(
        f"{arrival:.1f}",
        (arrival, 150),
        xytext=(0, -20),
        textcoords="offset points",
        ha="center",
    )
    ax.set(
        xlabel="Year",
        ylabel="Position of the salt (m)",
        xlim=(2023.5, 2029.2),
        ylim=(40, 165),
    )
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.grid(alpha=0.3)
    save(figure, "examples/salt_front.png")


if __name__ == "__main__":
    make_front()
