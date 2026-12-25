"""Draw the figure of "Hydraulic section: Plan of the tests"."""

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


def conductivity(x, depth):
    """A sand between 3 and 9 m, cut by clay after 30 m."""
    k = np.where(x > 30, 5e-5, 3e-4)
    k = np.where(depth < 3, 3e-5, k)
    return np.where(depth > 9, 1e-5, k)


def make_plans():
    """The error of four plans of tests."""
    survey = wx.make_survey(
        "dipole_dipole", n_electrodes=25, spacing=2.5
    )
    mesh = wx.Mesh2D.from_survey(survey)
    k = conductivity(mesh.centers["x"], mesh.centers["depth"])
    ground = wx.Ground2D(mesh, 100 * (k / 1e-4) ** 0.4)
    ert = wx.ERT().fit(ground.simulate(survey, random_state=0))
    five, three = (2.5, 5, 7.5, 10, 12.5), (2.5, 6, 11)
    plans = [
        ((17.5, 42.5), five),
        ((17.5, 30, 42.5), three),
        ((17.5, 30, 42.5), five),
        ((17.5, 25, 35, 42.5), three),
    ]
    figure, ax = plt.subplots(figsize=(8.4, 4.2), layout="constrained")
    names = []
    for i, (xs, depths) in enumerate(plans):
        places = [(x, depth) for x in xs for depth in depths]
        factors = []
        for seed in range(3):
            tests = wx.simulate_flow_tests(
                mesh, k, places, random_state=seed
            )
            water = wx.HydraulicSection().fit(tests, guide=ert)
            zone = water.section_
            zone = zone[
                zone["x"].between(18, 42)
                & zone["depth"].between(1, 13)
            ]
            true = conductivity(zone["x"], zone["depth"])
            away = np.abs(np.log(zone["conductivity"] / true))
            factors.append(np.exp(away.mean()))
        color = "#d9730d" if len(xs) == 2 else "#15458f"
        ax.plot([i] * 3, factors, "o-", color=color, ms=9)
        names.append(
            f"{len(xs)} boreholes\n{len(depths)} depths\n"
            f"{len(places)} tests"
        )
    ax.set_xticks(range(4), names)
    ax.set(
        ylabel="Error of the section (factor)",
        ylim=(1, 6.5),
        xlim=(-0.5, 3.5),
    )
    ax.grid(axis="y", alpha=0.3)
    save(figure, "user_guide/hydraulic_plans.png")


if __name__ == "__main__":
    make_plans()
