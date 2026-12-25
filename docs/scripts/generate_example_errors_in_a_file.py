"""Draw the figures of the page "Errors in a field file"."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _look import dress

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def make_errors():
    """The map of the stations, and the three lines."""
    table = wx.datasets.load_tankesse()
    wrong = table["station"] == 980
    table.loc[wrong, "northing"] = 894887  # as published
    step = np.hypot(table["easting"].diff(), table["northing"].diff())
    figure, (left, right) = plt.subplots(
        1,
        2,
        figsize=(13, 4.6),
        layout="constrained",
        width_ratios=[1, 2],
    )
    colors = ("#15458f", "#6b8e23", "#8a5aa8")
    for i, color in enumerate(colors, start=1):
        line = table[(table["line"] == i) & ~wrong]
        left.plot(
            line["easting"],
            line["northing"],
            ".",
            color=color,
            label=f"line {i}",
        )
        right.plot(
            line["station"],
            line["resistivity"],
            ".-",
            color=color,
        )
        erp = wx.ResistivityProfiling().fit(line)
        right.plot(
            erp.station_, erp.resistivity_, "v", color="#d9730d", ms=11
        )
        right.annotate(
            f"{erp.station_:.0f} m",
            (erp.station_, erp.resistivity_),
            xytext=(0, -20),
            textcoords="offset points",
            ha="center",
        )
    left.plot(
        table["easting"][wrong],
        table["northing"][wrong],
        "X",
        color="#d9730d",
        ms=11,
        label="station 980",
    )
    left.set(xlabel="Easting (m)", ylabel="Northing (m)")
    left.ticklabel_format(useOffset=False, style="plain")
    left.tick_params(axis="x", rotation=30)
    left.legend(frameon=False, loc="center left")
    left.grid(alpha=0.3)
    starts = table["station"][(step > 100) & (step < 500)]
    for start in starts:
        right.axvline(start - 5, color="gray", ls="--")
    right.set(
        xlabel="Station (m)",
        ylabel="Resistivity (ohm.m)",
        yscale="log",
        ylim=(24, 260),
    )
    right.set_yticks([30, 50, 100, 200], ["30", "50", "100", "200"])
    right.minorticks_off()
    right.grid(alpha=0.3)
    save(figure, "examples/tankesse_errors.png")


def make_steps():
    """The distance between neighbours, all along the file."""
    table = wx.datasets.load_tankesse()
    table.loc[table["station"] == 980, "northing"] = 894887
    step = np.hypot(table["easting"].diff(), table["northing"].diff())
    figure, ax = plt.subplots(figsize=(9, 4.4), layout="constrained")
    ax.plot(table["station"], step, ".-", color="#0b6e99")
    far = step > 100
    ax.plot(table["station"][far], step[far], "o", color="#d9730d")
    for text, x, y, side in (
        ("new line", 190, 131, "center"),
        ("new line", 680, 282, "center"),
        ("wrong number", 965, 1002, "right"),
    ):
        ax.annotate(
            text,
            (x, y),
            xytext=(0, 9),
            textcoords="offset points",
            ha=side,
        )
    ax.set(
        yscale="log",
        ylim=(1, 2000),
        xlabel="Station (m)",
        ylabel="Distance to the station before (m)",
    )
    ax.set_yticks([10, 100, 1000], ["10", "100", "1000"])
    ax.grid(alpha=0.3)
    save(figure, "examples/tankesse_steps.png")


def make_anomaly():
    """The anomaly at 220 m, before and after the cut."""
    table = wx.datasets.load_tankesse()
    parts = {
        "Read as one line": table.drop(
            columns=["line", "easting", "northing"]
        ),
        "Second line alone": table[table["line"] == 2],
    }
    figure, axes = plt.subplots(
        1, 2, figsize=(11, 4.4), sharey=True, layout="constrained"
    )
    for ax, (name, part) in zip(axes, parts.items(), strict=True):
        erp = wx.ResistivityProfiling().fit(part)
        erp.plot(ax)
        for legend in (*figure.legends, ax.get_legend()):
            if legend is not None:
                legend.remove()
        ax.axvline(185, color="0.4", ls="--")
        ax.set_title(
            f"{name}: shape {erp.shape_}, {erp.power_:.0f} m wide",
            loc="left",
        )
        ax.set(xlabel="Station (m)", xlim=(115, 335), ylabel="")
    axes[0].set_ylabel("Resistivity (ohm.m)")
    save(figure, "examples/tankesse_anomaly.png")


if __name__ == "__main__":
    make_errors()
    make_steps()
    make_anomaly()
