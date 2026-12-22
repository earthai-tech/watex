"""Draw the figures of the page about resistivity profiling."""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / "user_guide" / name
    file.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def make_profiles():
    """The best station, then the best one far from a waste site."""
    line = wx.datasets.load_gbalo(line=3)
    figure, axes = plt.subplots(
        2, 1, figsize=(8, 7.5), sharex=True, layout="constrained"
    )
    wx.ResistivityProfiling().fit(line).plot(axes[0])
    wx.ResistivityProfiling(constraints={360: "waste site"}).fit(
        line
    ).plot(axes[1])
    save(figure, "profiling_gbalo_constraint.png")


def draw_anatomy():
    """The width, the depth and the two parts of sfi."""
    erp = wx.ResistivityProfiling().fit(wx.datasets.load_gbalo(line=3))
    zone = erp.zone_
    x = zone["station"].to_numpy()
    rho = zone["resistivity"].to_numpy()
    low = int(np.argmin(rho))
    level = min(rho[0], rho[-1])
    crossing = np.interp(level, rho[low:], x[low:])
    figure, ax = plt.subplots(figsize=(9, 5.4), layout="constrained")
    line = erp.data_
    ax.plot(line["station"], line["resistivity"], "o-", color="0.75")
    ax.plot(x, rho, "o-", color="#0b6f94", linewidth=2.5)
    under = np.linspace(x[0], crossing, 200)
    ax.fill_between(
        under,
        np.interp(under, x, rho),
        level,
        color="#0b6f94",
        alpha=0.15,
    )
    ax.hlines(level, x[0], crossing, color="#f7931e", linestyle="--")
    arrow = {"arrowstyle": "<->", "linewidth": 1.6}
    ax.annotate("", (x[0], 390), (x[-1], 390), arrowprops=arrow)
    ax.text(360, 330, "power, 40 m", ha="center", va="center")
    ax.annotate(
        "", (385, rho.min()), (385, rho.max()), arrowprops=arrow
    )
    ax.text(387, 1000, "magnitude, 1130 ohm.m", va="center")
    orange = {**arrow, "color": "#c96a00"}
    ax.annotate("", (x[0], 1530), (crossing, 1530), arrowprops=orange)
    ax.text(357, 1580, "width under the line", ha="center")
    ax.annotate("", (360, rho.min()), (360, level), arrowprops=orange)
    ax.text(
        359, 1230, "depth\nunder\nthe line", va="center", ha="right"
    )
    ax.set(
        xlim=(325, 412),
        ylim=(280, 1780),
        xlabel="Station (m)",
        ylabel="Apparent resistivity (ohm.m)",
        title=f"sfi = {erp.sfi_:.3f}",
    )
    save(figure, "profiling_anatomy.png")


def draw_tankesse():
    """The three lines of Tankesse."""
    figure, axes = plt.subplots(
        3, 1, figsize=(9, 9), sharey=True, layout="constrained"
    )
    for number, ax in enumerate(axes, 1):
        data = wx.datasets.load_tankesse(line=number)
        with warnings.catch_warnings():
            # The page speaks of the jump in the coordinates.
            warnings.simplefilter("ignore")
            erp = wx.ResistivityProfiling().fit(data)
        erp.plot(ax)
        ax.set_title(
            f"Line {number}: {ax.get_title(loc='left')}", loc="left"
        )
        ax.set_ylabel("Resistivity (ohm.m)")
        ax.get_legend().remove()
    save(figure, "profiling_tankesse.png")


def draw_map():
    """The lines of Gbalo with their stations to drill."""
    figure, ax = plt.subplots(figsize=(7.5, 6), layout="constrained")
    data = wx.datasets.load_gbalo()
    dots = ax.scatter(
        data["easting"],
        data["northing"],
        c=data["resistivity"],
        cmap="viridis",
        s=45,
    )
    figure.colorbar(dots, label="Apparent resistivity (ohm.m)")
    for number, line in data.groupby("line"):
        erp = wx.ResistivityProfiling().fit(line.drop(columns="line"))
        place = erp.coordinates_
        ax.plot(
            place["easting"],
            place["northing"],
            "v",
            color="#e4572e",
            markeredgecolor="white",
            markersize=13,
        )
        ax.annotate(
            f"line {number}, {erp.station_:g} m",
            (place["easting"], place["northing"]),
            xytext=(12, 6),
            textcoords="offset points",
        )
    ax.set(xlabel="Easting (m)", ylabel="Northing (m)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.tick_params(axis="x", labelrotation=30)
    save(figure, "profiling_map.png")


if __name__ == "__main__":
    make_profiles()
    draw_anatomy()
    draw_tankesse()
    draw_map()
