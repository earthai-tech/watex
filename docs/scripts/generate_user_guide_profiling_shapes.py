"""Draw the seven shapes and the four types of an anomaly."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / "user_guide" / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


HIGH, LOW = 1000, 300
CURVES = {
    "V": ([0, 110, 150, 190, 290], [HIGH, HIGH, LOW, HIGH, HIGH]),
    "H": (
        [0, 110, 120, 180, 190, 290],
        [HIGH, HIGH, LOW, LOW, HIGH, HIGH],
    ),
    "W": (
        [0, 100, 120, 150, 180, 200, 290],
        [HIGH, HIGH, LOW, 700, 320, HIGH, HIGH],
    ),
    "C": ([0, 120, 170, 290], [HIGH, HIGH, LOW, 310]),
    "K": (
        [0, 100, 130, 160, 190, 290],
        [HIGH, HIGH, LOW, 550, 320, 400],
    ),
    "M": (
        [0, 80, 120, 150, 180, 220, 290],
        [LOW, LOW, HIGH, 600, HIGH, LOW, LOW],
    ),
}


def draw_shapes():
    """One simulated profile for each letter."""
    x = np.arange(0, 300, 10.0)
    lines = {name: np.interp(x, *c) for name, c in CURVES.items()}
    round_low = np.sqrt(np.clip(1 - ((x - 150) / 55) ** 2, 0, None))
    lines["U"] = HIGH - (HIGH - LOW) * round_low
    figure, axes = plt.subplots(
        2, 4, figsize=(13, 5.6), sharey=True, layout="constrained"
    )
    for ax, name in zip(axes.flat, "VUHWCKM", strict=False):
        line = pd.DataFrame({"station": x, "resistivity": lines[name]})
        # The dip of M is not the lowest value of its line.
        station = 150 if name == "M" else None
        erp = wx.ResistivityProfiling(station=station).fit(line)
        if erp.shape_ != name:
            raise RuntimeError(f"{name} was read as {erp.shape_}")
        erp.plot(ax)
        ax.set(xlabel="Station (m)", ylabel="")
        ax.get_legend().remove()
    for row in axes:
        row[0].set_ylabel("Resistivity (ohm.m)")
    axes[1, 3].axis("off")
    save(figure, "profiling_shapes.png")


TYPES = {
    "NC": ([0, 130, 150, 170, 290], [HIGH, HIGH, LOW, HIGH, HIGH]),
    "EC": (
        [0, 90, 110, 150, 190, 210, 290],
        [HIGH, HIGH, 320, LOW, 320, HIGH, HIGH],
    ),
    "CP": (
        [0, 80, 110, 150, 190, 220, 290],
        [1000, 1000, 760, 710, 760, 1000, 1000],
    ),
    "CB2P": (
        [0, 120, 150, 180, 290],
        [HIGH, HIGH, LOW, 420, 400],
    ),
}


def draw_types():
    """One simulated profile for each type, and what decides."""
    x = np.arange(0, 300, 10.0)
    figure, axes = plt.subplots(
        1, 4, figsize=(14, 3.9), sharey=True, layout="constrained"
    )
    for ax, (name, curve) in zip(axes, TYPES.items(), strict=True):
        line = pd.DataFrame(
            {"station": x, "resistivity": np.interp(x, *curve)}
        )
        erp = wx.ResistivityProfiling().fit(line)
        if erp.type_ != name:
            raise RuntimeError(f"{name} was read as {erp.type_}")
        erp.plot(ax)
        ax.set(xlabel="Station (m)", ylabel="", ylim=(0, 1250))
        ax.get_legend().remove()
        style = {"color": "#c2410c", "linewidth": 1.6}
        if name == "CB2P":
            rho = line["resistivity"]
            for part, begin, end in (
                (rho[x <= erp.station_], x[0], erp.station_),
                (rho[x >= erp.station_], erp.station_, x[-1]),
            ):
                level = part.median()
                ax.hlines(level, begin, end, linestyles="--", **style)
                ax.text(
                    (begin + end) / 2,
                    level + 40,
                    f"median {level:.0f}",
                    ha="center",
                    color=style["color"],
                )
            continue
        zone = erp.zone_["station"]
        ax.annotate(
            "",
            (zone.iloc[0], 130),
            (zone.iloc[-1], 130),
            arrowprops={"arrowstyle": "<->", **style},
        )
        ax.text(
            erp.station_,
            30,
            f"{erp.power_:g} m",
            ha="center",
            color=style["color"],
        )
        if name != "NC":
            level = 1.5 * erp.resistivity_
            ax.axhline(level, linestyle="--", **style)
            ax.text(
                5,
                level + 25,
                "1.5 times the minimum",
                color=style["color"],
                fontsize="small",
            )
    axes[0].set_ylabel("Resistivity (ohm.m)")
    save(figure, "profiling_types.png")


if __name__ == "__main__":
    draw_shapes()
    draw_types()
