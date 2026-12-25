"""Draw the figures of the page about the curves of soundings."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _look import dress
from matplotlib.ticker import LogLocator

import watex as wx
from watex.forward import LayeredEarth

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / "user_guide" / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


BLUE, ORANGE = "#15458f", "#f7931e"
GROUNDS = {
    "H": [100, 20, 500],
    "K": [50, 400, 80],
    "A": [20, 80, 500],
    "Q": [500, 100, 20],
}


def show_grid(ax):
    """The grid that a sounding is read on."""
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter("{x:g}")
    ax.yaxis.set_minor_formatter("")
    ax.grid(color="0.8")
    ax.grid(which="minor", color="0.92", linewidth=0.6)
    ax.set(xlabel="AB/2 (m)", ylabel="Resistivity (ohm.m)")


def draw_shapes():
    """The four curves of three layers."""
    ab2 = np.linspace(1, 100, 300)
    figure, axes = plt.subplots(
        2, 2, figsize=(9, 6.5), sharex=True, layout="constrained"
    )
    for ax, (name, rho) in zip(
        axes.flat, GROUNDS.items(), strict=True
    ):
        curve = LayeredEarth(rho, [2, 15]).response(ab2)
        ax.plot(ab2, curve, color=BLUE, linewidth=2.5, label="Curve")
        ax.stairs(
            rho,
            [0, 2, 17, 100],
            baseline=None,
            color=ORANGE,
            linewidth=1.8,
            label="Layers, against the depth (m)",
        )
        show_grid(ax)
        ax.label_outer()
        ax.set(title=f"Shape {name}", ylim=(12, 900))
    axes[0, 0].legend(loc="lower right")
    save(figure, "sounding_four_shapes.png")


def draw_parts():
    """The parts of SE1, before and after they are joined."""
    data = wx.datasets.load_boundiali(sounding="SE1")
    ves = wx.VerticalSounding().fit(data)
    figure, axes = plt.subplots(
        1, 2, figsize=(10, 4.4), sharey=True, layout="constrained"
    )
    colors = ["#d55e00", "#0072b2", "#009e73", "#cc79a7"]
    parts = data.groupby("mn2")
    for color, (mn2, part) in zip(colors, parts, strict=True):
        factor = ves.segments_[mn2]
        label = f"MN/2 = {mn2:g} m"
        rho = part["resistivity"]
        for ax, y in zip(axes, (rho, rho / factor), strict=True):
            ax.plot(part["ab2"], y, "o-", color=color, label=label)
    ab2 = np.linspace(1, 110, 300)
    model = LayeredEarth(ves.resistivity_, ves.thickness_)
    axes[1].plot(ab2, model.response(ab2), "k", label="Model")
    for ax, title in zip(axes, ("As measured", "Joined"), strict=True):
        show_grid(ax)
        ax.label_outer()
        ax.set_title(title)
        ax.legend()
    save(figure, "sounding_joined_parts.png")


if __name__ == "__main__":
    draw_shapes()
    draw_parts()
