"""Draw the figures of the tutorial on the Fengjiaping landslide."""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from _look import dress

import watex as wx

SOURCE = Path(__file__).parents[1] / "source"
DATA = SOURCE / "user_guide" / "tutorials" / "landslide" / "data"
IMAGES = SOURCE / "images" / "tutorials" / "landslide"
PAGES = SOURCE / "_static" / "view3d"
BLUE, ORANGE = "#15458f", "#e8590c"


def fit_lines():
    """Invert the lines, with the electrodes at their places."""
    electrodes = pd.read_csv(DATA / "electrodes.csv")
    lines = {}
    for name, places in electrodes.groupby("line"):
        survey = wx.read_ert(DATA / f"{name}.csv")
        survey = survey.with_electrodes(places)
        lines[name] = (wx.ERT().fit(survey), places)
    return lines


def draw_crossings(view, lines):
    """Compare the lines where they cross."""
    figure, axes = plt.subplots(
        1, 3, figsize=(10, 4), sharey=True, layout="constrained"
    )
    for ax, row in zip(axes, view.crossings.itertuples(), strict=True):
        places = (
            (row.line, row.x, BLUE),
            (row.other, row.other_x, ORANGE),
        )
        for name, x, color in places:
            section = lines[name][0].section_.dropna()
            near = section[(section["x"] - x).abs() < 1.2]
            curve = near.groupby("depth")["resistivity"].median()
            ax.semilogx(
                curve,
                curve.index,
                "o-",
                color=color,
                linewidth=2,
                markersize=4,
                label=f"{name}, at {x:.0f} m",
            )
        ax.set(
            title=f"{row.line} and {row.other}",
            xlabel="Resistivity (ohm.m)",
            xlim=(6, 300),
            ylim=(6, 0),
        )
        ax.grid(which="both", color="#dee2e6", linewidth=0.6)
        ax.legend(frameon=False, loc="lower right")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Depth (m)")
    save(figure, "crossing.png")


def save(figure, name):
    """Write a figure of the tutorial."""
    IMAGES.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(IMAGES / name, dpi=130)
    plt.close(figure)


def main():
    """Draw the four figures and the page that turns."""
    lines = fit_lines()
    save(lines["L1"][0].plot("section").figure, "line.png")
    view = wx.View3D(
        lines, marks={"Water goes down": {"L1": [(93, 12)]}}
    )
    save(view.plot().figure, "sections.png")
    depths = [1, 2, 3, 4]
    save(view.plot("slices", depths=depths).figure, "maps.png")
    draw_crossings(view, lines)
    PAGES.mkdir(parents=True, exist_ok=True)
    view.save(
        PAGES / "landslide.html",
        depths=depths,
        title="Fengjiaping landslide",
    )


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main()
