"""Draw the figures of the pages about the tables of boreholes."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import watex as wx

SOURCE = Path(__file__).parents[1] / "source"
DATA = SOURCE / "user_guide/boreholes/data"
IMAGES = SOURCE / "images/user_guide"
LINE = [(950, 2000), (1250, 2000)]


def read_water():
    """Return the boreholes of the village."""
    names = "rocks", "construction", "fill", "inflows"
    return wx.Boreholes(
        {name: DATA / f"water_{name}.csv" for name in names},
        DATA / "water_collars.csv",
    )


def draw_real_log():
    """Draw a borehole of the Hongliu coal mine."""
    table = wx.datasets.load_hongliu()
    holes = wx.Boreholes({"logs": table}).rename(
        "strata",
        {
            "coarse-grained sandstone": "coarse sandstone",
            "medium-grained sandstone": "medium sandstone",
            "fine-grained sandstone": "fine sandstone",
        },
    )
    return holes.plot(
        "H604",
        ["strata", "aquifer_group", "resistivity", "natural_gamma"],
        limits=(400, 700),
        title="H604, Hongliu coal mine",
    )


def draw_line():
    """Draw the boreholes over the section of the same line."""
    holes = read_water()
    plan = wx.make_survey(n_electrodes=31, spacing=10)
    mesh = wx.Mesh2D.from_survey(plan)
    x, depth = mesh.centers["x"], mesh.centers["depth"]
    base = np.interp(x, [60, 115, 180, 240], [16, 24, 31, 19])
    rock = np.interp(x, [60, 115, 180, 240], [21, 33, 46, 23])
    rho = np.select(
        [depth < 4, depth < base, depth < rock], [700, 60, 250], 2500
    )
    ert = wx.ERT(error="auto").fit(
        wx.Ground2D(mesh, rho).simulate(plan, random_state=0)
    )
    found = holes.find_top("granite", line=LINE, max_distance=20)
    refined = ert.refine(boreholes=found, rock=2500)
    figure, axes = plt.subplots(
        2, 1, figsize=(9.5, 7.2), layout="constrained"
    )
    holes.plot_line(
        LINE, max_distance=20, width=9, ax=axes[0], flat=True
    )
    refined.plot(ax=axes[1])
    axes[0].set_xlim(axes[1].get_xlim())
    return figure


def main():
    """Save the figures."""
    for name, figure in (
        ("borehole_log_hongliu", draw_real_log()),
        ("boreholes_along_a_line", draw_line()),
    ):
        figure.savefig(
            IMAGES / f"{name}.png", dpi=130, bbox_inches="tight"
        )
        plt.close(figure)


if __name__ == "__main__":
    main()
