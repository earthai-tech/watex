"""Draw the figures of the page about the volume of a quarry."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress

import watex as wx

IMAGES = Path(__file__).parents[1] / "source/images/user_guide"


def find_top(x, y):
    """Return the depth of the good rock."""
    return 7 + 3 * np.sin(x / 25) * np.cos(y / 30) + y / 40


def measure(start, end):
    """Simulate and fit a line of 24 electrodes over the rock."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=24, spacing=5)
    mesh = wx.Mesh2D.from_survey(plan)
    cells = mesh.centers
    part = cells["x"].clip(0, 115) / 115
    x = start[0] + part * (end[0] - start[0])
    y = start[1] + part * (end[1] - start[1])
    top = find_top(x, y)
    rho = np.where(cells["depth"] > top, 4000, 90)
    rho = np.where(cells["depth"] < 1.5, 700, rho)
    line = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)
    return wx.ERT().fit(line)


def estimate():
    """Return the quarry of the page."""
    places = {f"E{y}": [(0, y), (115, y)] for y in (10, 57, 105)}
    places["C60"] = [(60, 0), (60, 115)]
    lines = {
        name: (measure(*ends), ends) for name, ends in places.items()
    }
    block = wx.make_block(lines, cell=5)
    holes = pd.DataFrame(
        {
            "easting": [20, 100, 35, 95, 65],
            "northing": [15, 25, 80, 95, 55],
        }
    )
    holes["top"] = find_top(holes["easting"], holes["northing"])
    return wx.QuarryEstimate(floor=15, density=(2.6, 2.7)).fit(
        block,
        boreholes=holes,
        permit=[(5, 12), (110, 12), (110, 100), (5, 100)],
    )


def main():
    """Draw the map, the range and the pit."""
    quarry = estimate()
    for kind in ("map", "range"):
        figure = quarry.plot(kind).figure
        dress(figure)
        figure.savefig(
            IMAGES / f"quarry_{kind}.png", dpi=110, bbox_inches="tight"
        )
        plt.close(figure)
    draw_pit(quarry)


def draw_pit(quarry):
    """Draw the rock and the pit, with the boreholes to drill."""
    holes = quarry.plan_boreholes(2)
    figure = plt.figure(figsize=(14, 5.6))
    # Both exist before the first drawing, to share the figure.
    axes = [
        figure.add_subplot(1, 2, i, projection="3d") for i in (1, 2)
    ]
    for kind, ax in zip(("rock", "pit"), axes, strict=True):
        quarry.plot(kind, ax, holes=holes)
    dress(figure)
    figure.savefig(
        IMAGES / "quarry_rock_and_pit.png",
        dpi=110,
        bbox_inches="tight",
    )
    plt.close(figure)


if __name__ == "__main__":
    main()
