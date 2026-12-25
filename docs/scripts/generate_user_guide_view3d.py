"""Draw the figures of the page about sections in 3D."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress

import watex as wx

SOURCE = Path(__file__).parents[1] / "source"
IMAGES = SOURCE / "images" / "user_guide"
PAGES = SOURCE / "_static" / "view3d"
PLACES = {
    "L0": [(0, 0), (115, 0)],
    "L40": [(0, 40), (115, 40)],
    "L80": [(0, 80), (115, 80)],
    "C1": [(45, -15), (45, 100)],
}


def rock_top(x, y):
    """Return the depth of the rock under a buried valley."""
    away = (x - 35 - 0.45 * y) / 22
    return 3 + 11 * np.exp(-(away**2))


def measure(start, end):
    """Simulate and fit a line of 24 electrodes."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=24, spacing=5)
    mesh = wx.Mesh2D.from_survey(plan)
    cells = mesh.centers
    part = cells["x"].clip(0, 115) / 115
    x = start[0] + part * (end[0] - start[0])
    y = start[1] + part * (end[1] - start[1])
    rock = cells["depth"] > rock_top(x, y)
    ground = wx.Ground2D(mesh, np.where(rock, 1200, 80))
    return wx.ERT().fit(ground.simulate(plan, random_state=0))


def hills():
    """Return the elevation of points around the lines."""
    east, north = np.arange(-20, 141, 10), np.arange(-30, 121, 10)
    x, y = np.meshgrid(east, north)
    x, y = x.ravel(), y.ravel()
    valley = np.exp(-(((x - 35 - 0.45 * y) / 40) ** 2))
    return pd.DataFrame(
        {
            "easting": x,
            "northing": y,
            "elevation": 130 - 14 * valley + 0.06 * y,
        }
    )


def main():
    """Draw the fence, the maps and the page that turns."""
    holes = pd.DataFrame(
        {
            "name": ["B1", "B1", "B2", "B2"],
            "easting": [53, 53, 85, 85],
            "northing": [40, 40, 0, 0],
            "top": [0, 14, 0, 3],
            "bottom": [14, 20, 3, 15],
            "rock": ["Sand", "Granite", "Sand", "Granite"],
        }
    )
    x = np.arange(0, 116, 5.0)
    limits = {
        f"L{y}": np.column_stack([x, rock_top(x, y)])
        for y in (0, 40, 80)
    }
    lines = {n: (measure(*ends), ends) for n, ends in PLACES.items()}
    view = wx.View3D(
        lines,
        boreholes=holes,
        marks={"Top of the rock": limits},
        plan={"Road": [(100, -15), (75, 100)]},
    )
    depths = [2, 6, 10, 14]
    for kind, name, more in (
        ("fence", "view3d_fence", {}),
        ("slices", "view3d_maps", {"depths": depths}),
    ):
        figure = view.plot(kind, **more).figure
        dress(figure)
        figure.savefig(IMAGES / f"{name}.png", dpi=130)
        plt.close(figure)
    apart = wx.View3D(
        lines, fractures={"F1": {"L0": 35, "L40": 53, "L80": 71}}
    )
    figure = apart.plot(
        lines=["L0", "L40", "L80"], spacing="auto", frame="box"
    ).figure
    dress(figure)
    figure.savefig(IMAGES / "view3d_spaced.png", dpi=130)
    plt.close(figure)
    site = wx.View3D(lines, topography=hills())
    figure = site.plot("site").figure
    dress(figure)
    figure.savefig(IMAGES / "view3d_site.png", dpi=130)
    plt.close(figure)
    PAGES.mkdir(parents=True, exist_ok=True)
    view.save(
        PAGES / "valley.html", depths=depths, title="Buried valley"
    )


if __name__ == "__main__":
    main()
