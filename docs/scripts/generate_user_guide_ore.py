"""Draw the figures of the page about the grade of an ore body."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress

import watex as wx

IMAGES = Path(__file__).parents[1] / "source/images/user_guide"


def find_copper(x, y, depth):
    """Return the copper (%) of a body that goes down to the east."""
    away = np.abs(x - 210 - 0.6 * depth) / 30
    body = (away < 1) & (depth > 15) & (depth < 90)
    body &= (y > 20) & (y < 170)
    rich = 1.1 - 0.7 * away + 0.25 * np.sin(y / 25)
    return np.where(body, rich, 0.02)


def measure(y):
    """Simulate and fit a line of 24 electrodes across the ore."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=24, spacing=20)
    mesh = wx.Mesh2D.from_survey(plan)
    x, depth = mesh.centers["x"], mesh.centers["depth"]
    copper = find_copper(x, y, depth)
    rho = np.where(copper > 0.1, 500, 1200)
    rho = np.where(depth < 8, 150, rho)
    ground = wx.Ground2D(mesh, rho, chargeability=6 + 70 * copper)
    return wx.IP().fit(ground.simulate(plan, random_state=y))


def drill(collars):
    """Return the assays of boreholes, one sample every 3 m."""
    rows = []
    for hole in collars.itertuples():
        side, fall = np.radians([hole.azimuth, hole.dip])
        for start in range(0, int(hole.length), 3):
            along = start + 1.5
            copper = find_copper(
                hole.easting + along * np.cos(fall) * np.sin(side),
                hole.northing + along * np.cos(fall) * np.cos(side),
                along * np.sin(fall),
            )
            row = hole.hole, start, start + 3, round(float(copper), 2)
            rows.append(row)
    return pd.DataFrame(rows, columns=["hole", "from", "to", "Cu"])


def estimate():
    """Return the ore of the page."""
    lines = {
        f"L{y}": (measure(y), [(0, y), (460, y)])
        for y in range(0, 201, 50)
    }
    block = wx.make_block(lines, cell=20)
    collars = pd.DataFrame(
        {
            "hole": ["D1", "D2", "D3", "D4", "D5"],
            "easting": [290, 320, 270, 310, 150],
            "northing": [50, 100, 150, 150, 100],
            "azimuth": 270.0,
            "dip": 60.0,
            "length": 114.0,
        }
    )
    holes = wx.make_drillholes(collars, drill(collars), grade="Cu")
    ore = wx.OreEstimate(cutoff=0.3, density=(2.75, 2.85))
    return ore.fit(block, holes)


def show_truth(ore):
    """Print the ranges and the truth, for the table of the page."""
    block = ore.block_
    z, y, x = np.meshgrid(
        block.depth, block.northing, block.easting, indexing="ij"
    )
    copper = find_copper(x, y, z)[np.isfinite(ore.grades_)]
    copper = copper[copper >= ore.cutoff]
    mass = block.cell_volume * 2.8
    print(ore.ranges_, ore.link_, ore.fit_log_)
    print(ore.hide_boreholes())
    print(
        *(mass * len(copper), copper.mean()),
        mass * copper.sum() / 100,
    )


def main():
    """Draw the map, the body, the curves and the range."""
    ore = estimate()
    show_truth(ore)
    new = ore.plan_boreholes(3)
    print(new)
    for kind in ("map", "body", "curve", "range"):
        holes = new if kind in ("map", "body") else None
        figure = ore.plot(kind, holes=holes).figure
        dress(figure)
        # The view in 3D already fills its figure.
        box = None if kind == "body" else "tight"
        figure.savefig(
            IMAGES / f"ore_{kind}.png", dpi=110, bbox_inches=box
        )
        plt.close(figure)


if __name__ == "__main__":
    main()
