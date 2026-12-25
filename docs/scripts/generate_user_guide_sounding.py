"""Draw the figures of the page about soundings."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _look import dress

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


NAMES = ("SE1", "SE2", "SE3", "SE4")


def make_sounding():
    """The SE4 sounding of Boundiali with three layers."""
    data = wx.datasets.load_boundiali(sounding="SE4")
    figure, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    wx.VerticalSounding(n_layers=3).fit(data).plot(ax)
    save(figure, "sounding_boundiali_se4.png")


def draw_effects():
    """Change the depth of the rock, then the middle layer."""
    ab2 = np.geomspace(1, 300, 80)
    figure, axes = plt.subplots(
        1, 2, figsize=(11, 4.6), sharey=True, layout="constrained"
    )
    colors = ("#f7931e", "#333333", "#15458f")
    for thickness, color in zip((8, 18, 38), colors, strict=True):
        curve = LayeredEarth([150, 30, 1000], [2, thickness])
        axes[0].plot(
            ab2,
            curve.response(ab2),
            color=color,
            linewidth=2.2,
            label=f"rock at {thickness + 2} m",
        )
    for rho, color in zip((15, 30, 60), colors, strict=True):
        curve = LayeredEarth([150, rho, 1000], [2, 18])
        axes[1].plot(
            ab2,
            curve.response(ab2),
            color=color,
            linewidth=2.2,
            label=f"middle layer of {rho} ohm.m",
        )
    for ax in axes:
        ax.set(yscale="log", xlabel="AB/2 (m)")
        ax.grid(color="0.88")
        ax.grid(which="minor", color="0.95")
        ax.legend()
    axes[0].set_ylabel("Apparent resistivity (ohm.m)")
    save(figure, "sounding_effects.png")


def draw_residuals():
    """Two layers leave a wave, three layers do not."""
    data = wx.datasets.load_boundiali(sounding="SE4")
    figure, ax = plt.subplots(figsize=(8.5, 4.4), layout="constrained")
    for n, color in ((2, "#f7931e"), (3, "#15458f")):
        ves = wx.VerticalSounding(n_layers=n).fit(data)
        rho = ves.data_["resistivity"]
        ax.plot(
            ves.data_["ab2"],
            100 * (rho / ves.predicted_ - 1),
            "o",
            color=color,
            label=f"{n} layers",
        )
    ax.axhline(0, color="0.4", linewidth=1)
    ax.axhspan(-5, 5, color="0.93", zorder=0, label="Error, 5 %")
    ax.set(xlabel="AB/2 (m)", ylabel="Measured minus model (%)")
    ax.legend()
    save(figure, "sounding_residuals.png")


def draw_all():
    """The four curves, then the four columns."""
    figure = plt.figure(figsize=(11, 9), layout="constrained")
    top, bottom = figure.subfigures(2, 1, height_ratios=[1, 1.1])
    curves = top.subplots(1, 4, sharey=True)
    ax = bottom.subplots()
    colors = ("#e8c48f", "#5aa9c9", "#8a8f98")
    for i, (name, one) in enumerate(zip(NAMES, curves, strict=True)):
        data = wx.datasets.load_boundiali(sounding=name)
        ves = wx.VerticalSounding(n_layers=3).fit(data)
        place = np.linspace(1, data["ab2"].max(), 150)
        # Each MN has its own factor, which plot() removes too.
        factor = data["mn2"].map(ves.segments_)
        rho = data["resistivity"] / factor
        one.plot(data["ab2"], rho, "o", color="0.6")
        one.plot(place, ves.predict(place), color="#15458f")
        one.set(yscale="log", title=name, xlabel="AB/2 (m)")
        one.grid(color="0.9")
        one.grid(which="minor", color="0.95")
        limits = [0, *ves.depth_, 70]
        for j, color in enumerate(colors):
            ax.bar(
                i,
                limits[j + 1] - limits[j],
                bottom=limits[j],
                width=0.55,
                color=color,
            )
        for j in (1, 2):
            ax.text(
                i,
                (limits[j] + limits[j + 1]) / 2,
                f"{ves.resistivity_[j]:.0f} ohm.m",
                ha="center",
                va="center",
            )
        low, high = ves.layers_.loc[
            2, ["thickness_low", "thickness_high"]
        ]
        ax.plot(
            [i + 0.33] * 2,
            np.array([low, high]) + limits[1],
            color="black",
            marker="_",
        )
    curves[0].set_ylabel("Apparent resistivity (ohm.m)")
    ax.set_xticks(range(4), NAMES)
    ax.set(ylim=(70, 0), ylabel="Depth (m)")
    save(figure, "sounding_boundiali_all.png")


def draw_area():
    """The same sounding on two axes."""
    data = wx.datasets.load_boundiali(sounding="SE4")
    ves = wx.VerticalSounding(n_layers=3).fit(data)
    figure, axes = plt.subplots(
        1, 2, figsize=(13, 5.2), layout="constrained"
    )
    ves.plot(axes[0])
    ves.plot(axes[1], xscale="linear")
    save(figure, "sounding_ohmic_area.png")


def draw_two():
    """Two soundings in one figure."""
    models = {}
    for name in ("SE1", "SE4"):
        data = wx.datasets.load_boundiali(sounding=name)
        models[name] = wx.VerticalSounding(n_layers=3).fit(data)
    save(wx.plot_soundings(models).figure, "sounding_two.png")


if __name__ == "__main__":
    make_sounding()
    draw_effects()
    draw_residuals()
    draw_all()
    draw_area()
    draw_two()
