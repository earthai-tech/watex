"""Draw the figures of the page about slow simulators."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _look import dress

import watex as wx
from watex.forward import LayeredEarth

IMAGES = Path(__file__).parents[1] / "source" / "images"

PLAN = wx.make_survey(
    "dipole_dipole",
    n_electrodes=16,
    spacing=5,
    separations=[1, 2, 3, 4],
)
MESH = wx.Mesh2D.from_survey(PLAN)
PLACE = MESH.centers


def zone(rock, x):
    """Cells of a fracture zone, 10 m wide, under the soil."""
    beside = (PLACE["x"] - x).abs().to_numpy()
    part = np.clip((5 - beside) / 1.25 + 0.5, 0, 1)
    return part * (PLACE["depth"] > rock).to_numpy()


def line(rock, x, zone_rho):
    """What the electrodes measure over it."""
    thick = np.repeat(np.diff(MESH.depth), MESH.shape[1])
    under = np.clip((PLACE["depth"] - rock) / thick + 0.5, 0, 1)
    ground = 80 * (1500 / 80) ** under.to_numpy()
    part = zone(rock, x)
    ground = ground ** (1 - part) * zone_rho**part
    return wx.Ground2D(MESH, ground).response(PLAN)


def make_figure():
    """The check of the copy, and the chance of the zone."""
    fast = wx.Surrogate(
        {"rock": (2, 10), "x": (15, 60), "zone_rho": (40, 600)},
        n_simulations=60,
        n_jobs=-1,
        random_state=0,
    ).fit(line)
    truth = {"rock": 5.0, "x": 42.0, "zone_rho": 120.0}
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.03, len(PLAN))
    measured = line(**truth) * np.exp(noise)
    found = fast.match(measured, error=0.03)
    print(found.round(1), found.attrs["misfit"])

    figure, axes = plt.subplots(
        1, 2, figsize=(10.5, 4), layout="constrained"
    )
    others = {
        "rock": rng.uniform(2, 10, 30),
        "x": rng.uniform(15, 60, 30),
        "zone_rho": rng.uniform(40, 600, 30),
    }
    slow = [line(*case) for case in zip(*others.values(), strict=True)]
    axes[0].loglog(
        np.ravel(slow), fast.predict(others).ravel(), ".", ms=3
    )
    ends = [np.min(slow), np.max(slow)]
    axes[0].loglog(ends, ends, color="black", lw=0.8)
    axes[0].set_xlabel("Simulator (ohm.m)")
    axes[0].set_ylabel("Copy (ohm.m)")
    axes[0].set_title("30 grounds that it did not learn", loc="left")

    samples = found.attrs["samples"].sample(300, random_state=0)
    chance = np.mean(
        [
            zone(rock, x) > 0.5
            for rock, x in zip(
                samples["rock"], samples["x"], strict=True
            )
        ],
        axis=0,
    )
    rows = MESH.depth <= 28
    columns = (MESH.x >= 0) & (MESH.x <= 75)
    grid = 100 * chance.reshape(MESH.shape)
    grid = grid[: rows.sum() - 1][:, columns[:-1] & columns[1:]]
    image = axes[1].pcolormesh(
        MESH.x[columns], MESH.depth[rows], grid, cmap="Blues"
    )
    axes[1].plot(
        [37, 37, 47, 47],
        [25, 5, 5, 25],
        color="#d95f02",
        label="True zone",
    )
    axes[1].set_ylim(25, 0)
    axes[1].set_xlabel("Distance (m)")
    axes[1].set_ylabel("Depth (m)")
    axes[1].set_title("Chance of the fracture zone", loc="left")
    axes[1].legend(loc="lower left")
    figure.colorbar(image, label="%")
    file = IMAGES / "user_guide" / "surrogate.png"
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


AB2 = np.geomspace(2, 150, 14)
LIMITS = {
    "top": (50, 500),
    "clay": (5, 100),
    "rock": (300, 5000),
    "h1": (1, 10),
    "h2": (3, 40),
}


def sounding(top, clay, rock, h1, h2):
    """A sounding over soil, clay and rock."""
    ground = LayeredEarth([top, clay, rock], [h1, h2])
    return ground.response(AB2)


def learn(count, seed=0):
    """A copy of the sounding."""
    return wx.Surrogate(
        LIMITS, n_simulations=count, random_state=seed
    ).fit(sounding)


def make_simulations():
    """The error with more simulations, and three curves."""
    counts = [50, 100, 200, 400]
    errors = np.array(
        [[learn(n, seed).error_ for seed in range(10)] for n in counts]
    )
    figure, axes = plt.subplots(
        1, 2, figsize=(10.5, 4), layout="constrained"
    )
    axes[0].loglog(counts, 100 * errors, ".", color="#8fb8cc")
    axes[0].loglog(
        counts,
        100 * np.median(errors, axis=1),
        "o-",
        color="#15458f",
        label="Middle value",
    )
    axes[0].set_xticks(counts, counts)
    axes[0].set_yticks([0.5, 1, 2, 5, 10], [0.5, 1, 2, 5, 10])
    axes[0].minorticks_off()
    axes[0].set_xlabel("Simulations")
    axes[0].set_ylabel("Error of the copy (%)")
    axes[0].legend()
    copy = learn(200)
    cases = [
        (150, 20, 2000, 3, 12),
        (300, 60, 800, 6, 25),
        (80, 8, 4000, 2, 6),
    ]
    colors = ["#15458f", "#b85505", "#3a7d44"]
    for case, color in zip(cases, colors, strict=True):
        values = dict(zip(LIMITS, case, strict=True))
        axes[1].plot(AB2, sounding(*case), color=color)
        axes[1].plot(AB2, copy.predict(values), "o", color=color)
    axes[1].plot([], [], color="black", label="Simulator")
    axes[1].plot([], [], "o", color="black", label="Copy, 200 runs")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("AB/2 (m)")
    axes[1].set_ylabel("Apparent resistivity (ohm.m)")
    axes[1].grid(which="both", alpha=0.3)
    axes[1].legend()
    file = IMAGES / "user_guide" / "surrogate_simulations.png"
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def make_answers():
    """All the clays that explain one curve."""
    noise = np.random.default_rng(1).normal(0, 0.03, len(AB2))
    curve = sounding(150, 20, 2000, 3, 12) * np.exp(noise)
    copy = learn(200)
    found = copy.match(curve, error=0.03)
    samples = found.attrs["samples"].sample(600, random_state=0)
    figure, axes = plt.subplots(
        1, 2, figsize=(10.5, 4), layout="constrained"
    )
    axes[0].plot(
        samples["clay"], samples["h2"], ".", color="#1b9fd4", ms=4
    )
    axes[0].plot(20, 12, "*", color="#b85505", ms=15, label="Truth")
    axes[0].set_xlabel("Resistivity of the clay (ohm.m)")
    axes[0].set_ylabel("Thickness of the clay (m)")
    axes[0].legend()
    lines = [sounding(**c) for c in samples[:60].to_dict("records")]
    axes[1].plot(
        AB2, np.transpose(lines), color="#1b9fd4", lw=0.6, alpha=0.5
    )
    axes[1].plot(AB2, curve, "o", color="#b85505", label="Measured")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("AB/2 (m)")
    axes[1].set_ylabel("Apparent resistivity (ohm.m)")
    axes[1].grid(which="both", alpha=0.3)
    axes[1].legend()
    file = IMAGES / "user_guide" / "surrogate_answers.png"
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    make_figure()
    make_simulations()
    make_answers()
