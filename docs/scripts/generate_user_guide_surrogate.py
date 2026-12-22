"""Draw the figure of the page about slow simulators."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import watex as wx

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
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    make_figure()
