"""Draw the figures of the page "Plan of a field campaign"."""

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


def make_plans():
    """The three arrays that the team can use."""
    return {
        "Wenner": wx.make_survey(
            "wenner", n_electrodes=32, dipoles=range(1, 11)
        ),
        "dipole-dipole": wx.make_survey(
            "dipole_dipole", n_electrodes=32
        ),
        "short dipoles": wx.make_survey(
            "dipole_dipole", n_electrodes=32, dipoles=[1]
        ),
    }


def distances(plan, noise, places):
    """Distance between the fracture and the place that is found."""
    mesh = wx.Mesh2D.from_survey(plan)
    found = []
    for seed, x in enumerate(places):
        rho = mesh.fill(800)
        rho[mesh.box(depth=(0, 4))] = 150
        rho[mesh.box(x=(x - 5, x + 5), depth=(4, 40))] = 80
        line = wx.Ground2D(mesh, rho).simulate(
            plan, noise=noise, random_state=seed
        )
        table = wx.ERT(error=noise).fit(line).section_
        table = table[
            table["depth"].between(6, 16) & table["x"].between(20, 135)
        ]
        middle = table.groupby("x")["resistivity"].median()
        found.append(abs(float(middle.idxmin()) - x))
    return np.array(found)


def make_plan():
    """Three arrays on a quiet and on a noisy place."""
    plans = make_plans()
    rng = np.random.default_rng(0)
    places = rng.uniform(40, 115, 6).round()
    figure, axes = plt.subplots(
        1, 2, figsize=(10, 4.2), sharey=True, layout="constrained"
    )
    shift = np.linspace(-0.18, 0.18, places.size)
    for ax, noise in zip(axes, (0.03, 0.1), strict=True):
        for i, plan in enumerate(plans.values()):
            away = distances(plan, noise, places)
            color = np.where(away < 5, "#15458f", "#d9730d")
            ax.scatter(i + shift, away, c=color, s=55)
        ax.axhline(5, color="gray", ls="--")
        ax.set_xticks(
            range(3),
            [
                f"{name}\n{len(plan.to_frame())} measurements"
                for name, plan in plans.items()
            ],
        )
        ax.set_title(f"Error of {noise:.0%}")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Distance to the fracture (m)")
    save(figure, "examples/campaign_plan.png")


def make_points():
    """The place of each measurement under the line."""
    figure, axes = plt.subplots(
        3, 1, figsize=(9, 7), sharex=True, layout="constrained"
    )
    for ax, (name, plan) in zip(
        axes, make_plans().items(), strict=True
    ):
        x, depth = np.asarray(plan.pseudo_position()).T
        ax.plot(x, depth, "o", color="#0b6e99", ms=3.5)
        ax.set(ylim=(28, 0), ylabel="Depth (m)")
        ax.set_title(f"{name}, {len(x)} measurements", loc="left")
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Distance (m)")
    save(figure, "examples/campaign_points.png")


def make_voltages():
    """The part of the measurements over each voltage."""
    figure, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    colors = ("#0b6e99", "#d9730d", "#1a9e77")
    for color, (name, plan) in zip(
        colors, make_plans().items(), strict=True
    ):
        mesh = wx.Mesh2D.from_survey(plan)
        ground = wx.Ground2D(mesh, mesh.fill(80))
        line = ground.simulate(plan, noise=0, random_state=0)
        volts = np.sort(line.to_frame()["resistance"].abs() * 200)
        part = 100 * np.arange(volts.size, 0, -1) / volts.size
        ax.plot(volts, part, color=color, lw=2.2, label=name)
    ax.axvline(10, color="0.3", ls="--")
    ax.text(10.6, 4, "error of 10%, if the noise is 1 mV")
    ax.set(
        xscale="log",
        xlabel="Voltage over a clay of 80 ohm.m (mV)",
        ylabel="Measurements over this voltage (%)",
        ylim=(0, 103),
    )
    ax.xaxis.set_major_formatter("{x:g}")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    save(figure, "examples/campaign_voltages.png")


if __name__ == "__main__":
    make_plan()
    make_points()
    make_voltages()
