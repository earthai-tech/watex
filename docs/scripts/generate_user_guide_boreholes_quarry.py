"""Draw the figure of the page about the cores of a quarry."""

from pathlib import Path

import matplotlib.pyplot as plt

import watex as wx

SOURCE = Path(__file__).parents[1] / "source"
DATA = SOURCE / "user_guide/boreholes/data"
IMAGES = SOURCE / "images/user_guide"


def main():
    """Draw the log of a cored borehole."""
    holes = wx.Boreholes(
        {
            "core": DATA / "quarry_core.csv",
            "load": DATA / "quarry_point_load.csv",
            "tests": DATA / "quarry_tests.csv",
        },
        DATA / "quarry_collars.csv",
    )
    runs = holes.describe_core(
        "recovery",
        "RQD",
        fractures="fractures",
        point_load="Is50",
        unit="m",
    )
    cores = wx.Boreholes(
        {"core": runs, "tests": holes.tables["tests"]}, holes.collars
    )
    columns = ["rock", "recovery", "rqd", "fractures_per_m"]
    figure = cores.plot(
        "SC5",
        [*columns, "strength", "LA"],
        units={
            "recovery": "%",
            "rqd": "%",
            "strength": "MPa",
            "LA": "%",
        },
        height=6,
    )
    figure.savefig(
        IMAGES / "borehole_log_quarry.png",
        dpi=130,
        bbox_inches="tight",
    )
    plt.close(figure)


if __name__ == "__main__":
    main()
