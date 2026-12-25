"""Draw the figures of the page "Days from a latrine to a well"."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _look import dress
from matplotlib.colors import LogNorm

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def simulate_site():
    """The hydraulic section between the latrine and the well."""
    plan = wx.make_survey(
        "dipole_dipole", n_electrodes=25, spacing=2.5
    )
    mesh = wx.Mesh2D.from_survey(plan)
    k = mesh.fill(3e-5)
    k[mesh.box(depth=(3, 9))] = 3e-4
    k[mesh.box(depth=(9, np.inf))] = 1e-5
    line = wx.Ground2D(mesh, 100 * (k / 1e-4) ** 0.4).simulate(
        plan, random_state=0
    )
    places = [
        (x, depth)
        for x in (10, 30, 50)
        for depth in (2.5, 5, 7.5, 10, 12.5)
    ]
    tests = wx.simulate_flow_tests(mesh, k, places, random_state=0)
    ert = wx.ERT().fit(line)
    water = wx.HydraulicSection().fit(tests, guide=ert)
    section = water.section_
    between = section["x"].between(10, 50) & (section["depth"] < 13)
    return section[between]


def days(conductivity, distance=40):
    """Days of the water, for a slope of 0.30 m in 40 m."""
    slope, moving = 0.30 / 40, 0.20
    return distance * moving / (conductivity * slope) / 86400


def layers_of(section):
    """The value and the limits of each layer."""
    layers = section.groupby("depth")["conductivity"].median()
    edges = [0.0]
    for middle in layers.index:
        edges.append(2 * middle - edges[-1])
    mean = np.average(layers, weights=np.diff(edges))
    return layers, np.array(edges), float(mean)


def make_section(section):
    """The section with the latrine, the well and the water."""
    grid = section.pivot(
        index="depth", columns="x", values="conductivity"
    )
    _, edges, _ = layers_of(section)
    x = grid.columns.to_numpy()
    half = np.diff(x).mean() / 2
    figure, ax = plt.subplots(figsize=(10, 4.4), layout="constrained")
    image = ax.pcolormesh(
        np.append(x - half, x[-1] + half),
        edges,
        grid,
        cmap="YlGnBu",
        norm=LogNorm(5e-6, 6e-4),
    )
    figure.colorbar(image, label="Hydraulic conductivity (m/s)")
    ax.annotate(
        "",
        (47, 6.2),
        (13, 6.2),
        arrowprops={"arrowstyle": "->", "color": "white", "lw": 3},
    )
    for place, name in ((10, "latrine"), (50, "well")):
        ax.plot([place, place], [0, 13], color="black", lw=2.5)
        ax.text(place, -0.5, name, ha="center", fontweight="bold")
    ax.set(
        xlim=(6, 54),
        ylim=(13, -1.6),
        xlabel="Distance (m)",
        ylabel="Depth (m)",
    )
    save(figure, "examples/latrine_section.png")


def make_days(section):
    """The days for 40 m in each layer."""
    layers, edges, mean = layers_of(section)
    value = days(layers.to_numpy())
    figure, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    ax.barh(
        layers.index,
        value,
        height=np.diff(edges) * 0.92,
        color=np.where(value < 50, "#d9730d", "#0b6e99"),
    )
    ax.axvline(50, color="black", ls="--")
    ax.text(47, 5, "50 days", rotation=90, ha="right", va="center")
    ax.axvline(days(mean), color="0.45", ls=":", lw=2)
    ax.text(77, 5, "mean value", rotation=90, va="center")
    ax.set(
        xscale="log",
        xlim=(10, 2000),
        ylim=(13, 0),
        xlabel="Days for 40 m",
        ylabel="Depth (m)",
    )
    ax.xaxis.set_major_formatter("{x:g}")
    save(figure, "examples/latrine_days.png")


def make_distance(section):
    """The days against the distance."""
    layers, _, mean = layers_of(section)
    x = np.array([0, 120])
    figure, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    for name, value, color in (
        ("Best layer", float(layers.max()), "#d9730d"),
        ("Mean value", mean, "0.55"),
    ):
        ax.plot(x, days(value, x), color=color, lw=2.2, label=name)
        safe = 50 / days(value, 1)
        ax.plot(safe, 50, "o", color=color, ms=8)
        ax.annotate(
            f"{safe:.0f} m",
            (safe, 50),
            xytext=(6, -14),
            textcoords="offset points",
        )
    ax.axhline(50, color="black", ls="--")
    ax.axvline(40, color="#0b6e99")
    ax.text(41, 3, "place of the latrine", color="#0b6e99")
    ax.set(
        xlabel="Distance to the well (m)",
        ylabel="Days of the water",
        xlim=(0, 120),
        ylim=(0, 120),
    )
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    save(figure, "examples/latrine_distance.png")


if __name__ == "__main__":
    site = simulate_site()
    make_section(site)
    make_days(site)
    make_distance(site)
