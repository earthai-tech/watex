"""Draw the figures of the page about ERT sections."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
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


def simulate_line():
    """A fracture zone under a weathered layer."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=32, spacing=5)
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(600)
    rho[mesh.box(depth=(0, 4))] = 120
    rho[mesh.box(x=(70, 85), depth=(4, 40))] = 60
    ground = wx.Ground2D(mesh, rho)
    return ground, ground.simulate(plan, noise=0.03, random_state=0)


def make_section(ground, ert):
    """The true ground, then the views of the inversion."""
    figure, axes = plt.subplots(
        4, 1, figsize=(9, 12), layout="constrained"
    )
    ground.plot(axes[0])
    axes[0].set_title("The simulated ground")
    axes[0].set_xlim(0, 155)
    axes[0].set_ylim(-14, 1)
    ert.plot(["measured", "calculated", "section"], axes[1:])
    save(figure, "ert_fracture_zone.png")


def make_intervals(ert):
    """Both ends of the likely sections, and the chance of a zone."""
    ert.explore(random_state=0)
    figure, axes = plt.subplots(
        3, 1, figsize=(9, 10.5), layout="constrained"
    )
    ert.plot(["low", "high"], axes[:2])
    ert.plot_chance(axes[2], below=100)
    save(figure, "ert_intervals.png")


def draw_places(line):
    """Where each measurement looks."""
    figure, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    place = line.pseudo_position()
    ax.scatter(place["x"], place["depth"], s=12, color="0.65")
    ax.plot(line.electrodes["x"], [0] * 32, "v", color="black")
    table = line.to_frame()
    wanted = ((0, 5, 10, 15), (20, 30, 80, 90), (30, 45, 135, 150))
    colors = ("#f7931e", "#15458f", "#b0308a")
    for four, color in zip(wanted, colors, strict=True):
        used = np.sort(table[["a", "b", "m", "n"]], axis=1)
        row = np.abs(used - four).sum(axis=1).argmin()
        x, depth = place.iloc[row][["x", "depth"]]
        for electrode in used[row]:
            ax.plot(
                [electrode, x], [0, depth], color=color, linewidth=1
            )
        ax.plot(x, depth, "o", color=color, markersize=9)
    ax.invert_yaxis()
    ax.set(xlabel="Distance (m)", ylabel="Depth (m)")
    save(figure, "ert_pseudo_position.png")


def draw_fit(line, ert):
    """Measured against calculated values."""
    measured = line.to_frame()["resistivity"].to_numpy()
    away = 100 * np.log(measured / ert.predicted_)
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(11, 4.6), layout="constrained"
    )
    good = ert.weight_ >= 0.5
    for part, color in ((good, "#15458f"), (~good, "#f7931e")):
        left.loglog(
            ert.predicted_[part], measured[part], "o", color=color
        )
    ends = [measured.min(), measured.max()]
    left.plot(ends, ends, color="0.4", linewidth=1)
    left.set(xlabel="Calculated (ohm.m)", ylabel="Measured (ohm.m)")
    right.hist(away, bins=30, density=True, color="#9cc7d8")
    x = np.linspace(-12, 12, 200)
    bell = np.exp(-(x**2) / 18) / np.sqrt(18 * np.pi)
    right.plot(x, bell, color="0.3")
    right.set(xlabel="Difference (%)", ylabel="Part of the data")
    save(figure, "ert_fit.png")


def draw_boreholes(ert):
    """Two columns of the section, with their intervals."""
    table = ert.section_
    figure, axes = plt.subplots(
        1, 2, figsize=(9, 5.4), sharey=True, layout="constrained"
    )
    ground = {30: [120, 120, 600, 600], 78: [120, 120, 60, 60]}
    for ax, (x, true) in zip(axes, ground.items(), strict=True):
        nearest = (table["x"] - x).abs()
        part = table[nearest == nearest.min()]
        part = part.groupby("depth").median()
        ax.fill_betweenx(
            part.index,
            part["low"],
            part["high"],
            color="#9cc7d8",
            alpha=0.6,
            label="90% interval",
        )
        ax.plot(
            part["resistivity"],
            part.index,
            "o-",
            color="#15458f",
            label="Section",
        )
        limits = [0, 4, 4, 30]
        ax.plot(true, limits, "--", color="black", label="Truth")
        ax.set(
            xscale="log",
            ylim=(28, 0),
            xlabel="Resistivity (ohm.m)",
            xlim=(15, 2500),
            title=f"At {x} m",
        )
        ax.set_xticks([20, 50, 100, 200, 500, 1000, 2000])
        ax.xaxis.set_major_formatter("{x:g}")
        ax.xaxis.set_minor_formatter("")
        ax.grid(color="0.9")
    axes[0].set_ylabel("Depth (m)")
    axes[0].legend()
    save(figure, "ert_boreholes.png")


def draw_drilling_point(ert):
    """The chance of a low resistivity along the line."""
    table = ert.section_
    depth = table["depth"].between(6, 16)
    chance = ert.chance(below=100)[depth]
    along = chance.groupby(table["x"][depth]).mean()
    figure, ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
    ax.bar(along.index, along, width=2.2, color="#15458f")
    for x in (70, 85):
        ax.axvline(x, color="black", linestyle="--")
    ax.set(
        xlabel="Distance (m)",
        ylabel="Chance below 100 ohm.m",
        ylim=(0, 1),
    )
    save(figure, "ert_drilling_point.png")


def draw_stations(ert):
    """Names on the ground, and fixed colors."""
    levels = [30, 60, 100, 150, 250, 400, 600, 900]
    ax = ert.plot(stations={"BH1": 78, "road": 120}, levels=levels)
    save(ax.figure, "ert_stations.png")


if __name__ == "__main__":
    ground, line = simulate_line()
    ert = wx.ERT().fit(line)
    make_section(ground, ert)
    draw_places(line)
    draw_fit(line, ert)
    draw_stations(ert)
    make_intervals(ert)
    draw_boreholes(ert)
    draw_drilling_point(ert)
