"""Write the files of the pylon tutorial, and draw its figures.

The two places are invented. The files have the exact format of a
Syscal Pro and of a Garmin GPS.
"""

import sys
import warnings

import generate_tutorial_field_files as field
import matplotlib.pyplot as plt
import numpy as np
from generate_tutorial_field_files import (
    BLUE,
    INK,
    ORANGE,
    clean,
    save,
    write_gps,
    write_syscal,
)
from matplotlib.ticker import NullFormatter

import watex as wx
from watex.forward import LayeredEarth

HERE = "pylon"
DATA = field.SOURCE / "user_guide" / "tutorials" / HERE / "data"
IMAGES = field.SOURCE / "images" / "tutorials" / HERE
field.DATA, field.IMAGES = DATA, IMAGES
GROUNDS = {
    "P1": ([260, 1100, 60], [0.8, 4.2]),
    "P2": ([90, 30, 900], [1.2, 6.0]),
}
# The distance `a` between two electrodes of the Wenner array.
SPACES = [0.5, 1, 1.5, 2, 3, 5, 8, 10, 12, 15, 20, 25]
RODS = [1.5, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18]
PAINTS = {"dry ground": "#d9c39a", "gravel": "#c98f5a"}
PAINTS |= {"clay": "#a9c4d8", "hard rock": "#8a8580"}
NAMES = {
    "P1": ("dry ground", "gravel", "clay"),
    "P2": ("dry ground", "clay", "hard rock"),
}
LIMIT = 10


def write():
    DATA.mkdir(parents=True, exist_ok=True)
    a = np.array([*SPACES, 1.5, 8.0])
    a.sort()
    for number, (name, layers) in enumerate(GROUNDS.items()):
        rng = np.random.default_rng(number + 3)
        rho = LayeredEarth(*layers).response(1.5 * a, mn2=a / 2)
        rho *= 1 + 0.02 * rng.standard_normal(len(a))
        places = np.column_stack([-1.5 * a, 1.5 * a, -a / 2, a / 2])
        write_syscal(
            f"{name}.bin", places, rho, f"2026-03-0{number + 3} 08:40"
        )
    points = [(612240, 702315, 187), (612655, 702410, 181)]
    write_gps(
        "pylons_gps.txt",
        [(n, *p) for n, p in zip(GROUNDS, points, strict=True)],
    )
    (DATA / "LICENSE.txt").write_text(
        "The files of this folder are simulated for the WATex "
        "tutorials.\nThe places, the values and the coordinates do "
        "not exist.\n\nCC0 1.0: you may use them without "
        "conditions.\nhttps://creativecommons.org/publicdomain/"
        "zero/1.0/\n"
    )


def fit():
    return {
        name: wx.VerticalSounding(n_layers=3, array="wenner").fit(
            DATA / f"{name}.bin"
        )
        for name in GROUNDS
    }


def plot_ground(ax, models):
    """Draw the layers, with the longest rod that is worth it."""
    drawn = set()
    for i, (name, model) in enumerate(models.items()):
        depth = [0, *model.depth_, 14]
        for top, end, kind, rho in zip(
            depth[:-1],
            depth[1:],
            NAMES[name],
            model.resistivity_,
            strict=True,
        ):
            ax.bar(
                i,
                end - top,
                bottom=top,
                width=0.62,
                color=PAINTS[kind],
                edgecolor="white",
                label=None if kind in drawn else kind,
            )
            drawn.add(kind)
            ax.text(
                i - 0.06,
                (top + end) / 2,
                f"{rho:.0f} ohm.m",
                va="center",
                fontsize="small",
            )
        long = {"P1": 12, "P2": 5}[name]
        ax.plot([i - 0.15] * 2, [-0.4, long], color=INK, lw=3)
        ax.annotate(
            f"{long} m",
            (i - 0.15, long),
            (0, -13),
            textcoords="offset points",
            ha="center",
            weight="bold",
        )
    ax.set_xticks(range(len(models)), models)
    ax.set(ylabel="Depth (m)", ylim=(14, -0.6), xlim=(-0.5, 1.5))
    ax.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.07),
        ncols=4,
        columnspacing=1,
        handlelength=1.2,
    )
    clean(ax)


def plot_rods(ax, models):
    """Draw the resistance of one rod against its length."""
    for (name, model), color in zip(
        models.items(), (ORANGE, BLUE), strict=True
    ):
        ohms = [wx.earth_resistance(model, rod) for rod in RODS]
        ax.semilogy(RODS, ohms, "-o", color=color, ms=4)
        ax.annotate(
            name,
            (RODS[2], ohms[2]),
            (6, 6),
            textcoords="offset points",
            color=color,
            weight="bold",
        )
    ax.axhline(LIMIT, color=INK, ls="--", lw=1)
    ax.annotate(
        "limit of the project",
        (RODS[-1], LIMIT),
        (0, 5),
        textcoords="offset points",
        ha="right",
        fontsize="small",
    )
    ticks = [5, 10, 20, 50, 100, 200]
    ax.set_yticks(ticks, ticks)
    ax.set_yticks([], minor=True)
    ax.set(
        xlabel="Length of the rod (m)",
        ylabel="Resistance of one rod (ohm)",
    )
    ax.grid(True, axis="y", color="#e7e7e7")
    clean(ax)


def plot_curves(ax, models):
    for (name, model), color in zip(
        models.items(), (ORANGE, BLUE), strict=True
    ):
        data = wx.read_ves(DATA / f"{name}.bin")
        ground = LayeredEarth(model.resistivity_, model.thickness_)
        a = np.linspace(0.5, 25, 200)
        ax.semilogy(
            *(a, ground.response(1.5 * a, mn2=a / 2)), color=color
        )
        ax.semilogy(
            data["mn2"] * 2,
            data["resistivity"],
            "o",
            color=color,
            mec="white",
            ms=7,
            label=name,
        )
    ticks = [30, 50, 100, 200, 500]
    ax.set_yticks(ticks, ticks)
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set(
        xlabel="Distance a between two electrodes (m)",
        ylabel="Apparent resistivity (ohm.m)",
    )
    ax.grid(True, which="both", color="#e7e7e7")
    ax.legend(frameon=False)
    clean(ax)


def draw():
    IMAGES.mkdir(parents=True, exist_ok=True)
    models = fit()
    panels = (
        (plot_curves, "The measurements"),
        (plot_ground, "The ground and the rods"),
        (plot_rods, "The resistance"),
    )
    for plot, name in zip(
        (p for p, _ in panels),
        ("curves", "ground", "rods"),
        strict=True,
    ):
        figure, ax = plt.subplots(figsize=(7, 4.6))
        plot(ax, models)
        save(figure, f"{name}.png")
    figure, axes = plt.subplots(
        1, 3, figsize=(15, 4.8), layout="constrained"
    )
    for ax, (plot, title) in zip(axes, panels, strict=True):
        plot(ax, models)
        ax.set_title(title, loc="left", weight="bold")
    save(figure, "overview.png")


def draw_sbc():
    """Open the two soundings in SBC, and invert them."""
    import generate_app_figures as app

    app.FOLDER = IMAGES
    app.make_app()
    window = app.open_window(1280, 760)
    window.open_paths([str(DATA / f"{n}.bin") for n in GROUNDS])
    app.invert(window, window.invert_all)
    app.keep(window, "sbc")
    app.close(window)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    for name in sys.argv[1:] or ["write"]:
        globals()[name]()
