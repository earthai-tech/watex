"""Draw the technical sheet of a water borehole."""

from pathlib import Path

import matplotlib.pyplot as plt

import watex as wx

SOURCE = Path(__file__).parents[1] / "source"
DATA = SOURCE / "user_guide/boreholes/data"
IMAGES = SOURCE / "images/user_guide"


def main():
    """Draw the borehole whose screens miss the main inflow."""
    names = "rocks", "construction", "fill", "inflows"
    holes = wx.Boreholes(
        {name: DATA / f"water_{name}.csv" for name in names},
        DATA / "water_collars.csv",
    )
    figure = holes.plot_well(
        "F3", info={"Village": "Invented"}, title="Borehole F3"
    )
    figure.savefig(
        IMAGES / "borehole_sheet.png", dpi=130, bbox_inches="tight"
    )
    plt.close(figure)


if __name__ == "__main__":
    main()
