"""Draw the figures of the page about boreholes for ore."""

from pathlib import Path

import matplotlib.pyplot as plt

import watex as wx

SOURCE = Path(__file__).parents[1] / "source"
DATA = SOURCE / "user_guide/boreholes/data"
IMAGES = SOURCE / "images/user_guide"


def main():
    """Draw a log, a section and the control samples."""
    names = "rocks", "assays", "core"
    holes = wx.Boreholes(
        {name: DATA / f"ore_{name}.csv" for name in names},
        DATA / "ore_collars.csv",
        DATA / "ore_directions.csv",
    )
    log = holes.plot(
        "D9",
        ["rock", "alteration", "Cu", "Au", "recovery"],
        bars=["Cu"],
        log=["Au"],
        cutoffs={"Cu": 0.5, "Au": 1},
        units={"Cu": "%", "Au": "g/t", "recovery": "%"},
    )
    line = [(400, 290), (700, 290)]
    section = holes.plot_line(
        line, max_distance=5, stretch=1, title="Section 290 N"
    ).figure
    control = wx.AssayControl(DATA / "ore_controls.csv", limit=0.01)
    for name, figure in (
        ("borehole_log_ore", log),
        ("borehole_section_ore", section),
        ("borehole_control_samples", control.plot()),
    ):
        figure.savefig(
            IMAGES / f"{name}.png", dpi=130, bbox_inches="tight"
        )
        plt.close(figure)


if __name__ == "__main__":
    main()
