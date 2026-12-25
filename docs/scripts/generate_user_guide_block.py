"""Draw the figure of the page about 3D blocks."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress

import watex as wx

IMAGES = Path(__file__).parents[1] / "source/images/user_guide"


def in_ore(x, y, depth):
    """Say where the ore is."""
    part = ((x - 60) / 28) ** 2 + ((y - 40) / 18) ** 2
    return part + ((depth - 13) / 8) ** 2 < 1


def measure(start, end):
    """Simulate and fit a line of 24 electrodes over the ore."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=24, spacing=5)
    mesh = wx.Mesh2D.from_survey(plan)
    cells = mesh.centers
    part = cells["x"].clip(0, 115) / 115
    x = start[0] + part * (end[0] - start[0])
    y = start[1] + part * (end[1] - start[1])
    ore = in_ore(x, y, cells["depth"])
    ground = wx.Ground2D(
        mesh,
        np.where(ore, 20, 300),
        chargeability=np.where(ore, 80, 5),
    )
    return wx.IP().fit(ground.simulate(plan, random_state=0))


def main():
    """Draw the fence and the body."""
    places = {f"L{y}": [(0, y), (115, y)] for y in range(0, 81, 20)}
    places["C60"] = [(60, -15), (60, 100)]
    block = wx.make_block(
        {name: (measure(*ends), ends) for name, ends in places.items()}
    )
    holes = pd.DataFrame(
        {
            "easting": [60, 45, 95],
            "northing": [40, 30, 70],
            "top": [5, 8, np.nan],
            "bottom": [25, 25, 25],
        }
    )
    ore = wx.TargetBodies(
        resistivity=(None, 150), chargeability=(20, None), density=3
    ).fit(block, boreholes=holes)
    figure = plt.figure(figsize=(14, 5.6))
    left = figure.add_subplot(1, 2, 1)
    right = figure.add_subplot(1, 2, 2, projection="3d")
    block.plot(
        "fence",
        left,
        name="chargeability",
        lines=["L40", "L80", "C60"],
    )
    ore.plot(right)
    dress(figure)
    figure.savefig(
        IMAGES / "block_ore.png", dpi=110, bbox_inches="tight"
    )


if __name__ == "__main__":
    main()
