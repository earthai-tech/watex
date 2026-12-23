"""Write the files of the crossing tutorial, and draw its figures.

The town is invented. The files have the exact formats of a Syscal Pro
and of a Garmin GPS.
"""

import sys
import warnings

import generate_tutorial_field_files as field
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from generate_tutorial_field_files import (
    BLUE,
    GREEN,
    INK,
    ORANGE,
    clean,
    save,
    write_gps,
    write_syscal,
)

import watex as wx
from watex.forward import LayeredEarth
from watex.survey import ElectricalSurvey

HERE = "crossing"
DATA = field.SOURCE / "user_guide" / "tutorials" / HERE / "data"
IMAGES = field.SOURCE / "images" / "tutorials" / HERE
field.DATA, field.IMAGES = DATA, IMAGES
VIOLET = "#8f7fd6"
STATIONS = np.arange(0, 171, 5.0)
# Start and direction of each line, on the plan of the site.
LINES = {
    "L1": ((0, 0), (1, 0)),
    "L2": ((0, 60), (1, 0)),
    "T1": ((60, -40), (0, 1)),
    "T2": ((120, -40), (0, 1)),
}
# Stations of the zones of low resistivity: fractures and clay.
LOWS = {
    "L1": [(95, "fracture")],
    "L2": [(75, "fracture")],
    "T1": [(70, "fracture"), (145, "fracture")],
    "T2": [(60, "fracture"), (120, "clay")],
}
SOUNDINGS = {
    "SE1": ((86.5, 25.6), ([480, 70, 260], [2, 24])),
    "SE2": ((95, 0), ([520, 80, 700], [2, 17])),
    "SE3": ((120, 80), ([460, 35, 2500], [1.5, 11])),
}


def locate(u, v):
    """Return the invented place: x, y and elevation."""
    angle = np.radians(20)
    x = 455000 + u * np.cos(angle) - v * np.sin(angle)
    y = 915000 + u * np.sin(angle) + v * np.cos(angle)
    return x, y, 402 - 0.03 * u + 0.02 * v


def write():
    DATA.mkdir(parents=True, exist_ok=True)
    x = STATIONS
    places = np.column_stack([x - 100, x + 100, x - 5, x + 5])
    for i, (name, (start, way)) in enumerate(LINES.items()):
        survey = ElectricalSurvey(
            pd.DataFrame(places, columns=[*"abmn"])
        )
        mesh = wx.Mesh2D.from_survey(survey, cells=2, depth=120)
        rho = mesh.fill(1800)
        everywhere = (-np.inf, np.inf)
        rho[mesh.box(x=everywhere, depth=(0, 2))] = 480
        rho[mesh.box(x=everywhere, depth=(2, 10))] = 140
        for center, kind in LOWS[name]:
            wide = center - 11, center + 11
            if kind == "clay":
                rho[mesh.box(x=wide, depth=(1.5, 13))] = 30
                continue
            rho[mesh.box(x=wide, depth=(2, 20))] = 80
            deep = center - 7, center + 7
            rho[mesh.box(x=deep, depth=(20, 90))] = 220
        found = wx.Ground2D(mesh, rho).simulate(
            survey, noise=0.02, random_state=i
        )
        write_syscal(
            f"{name}.bin",
            places,
            found.data["resistivity"].to_numpy(),
            f"2026-04-1{i} 08:20:00",
        )
        write_gps(
            f"{name}_gps.txt",
            [
                (
                    f"{name}-{s:.0f}",
                    *locate(
                        start[0] + s * way[0], start[1] + s * way[1]
                    ),
                )
                for s in STATIONS[::2]
            ],
        )
    write_soundings()
    (DATA / "LICENSE.txt").write_text(
        "The files of this folder are simulated for the WATex "
        "tutorials.\nThe places, the values and the coordinates do "
        "not exist.\n\nCC0 1.0: you may use them without "
        "conditions.\nhttps://creativecommons.org/publicdomain/"
        "zero/1.0/\n"
    )


def write_soundings():
    rows = [(a, 0.5) for a in (1.5, 2, 3, 4, 6, 8, 10, 13)]
    rows += [(a, 2) for a in (10, 13, 18, 25, 32, 40, 50)]
    rows += [(a, 5) for a in (40, 50, 65, 80, 100, 125, 150)]
    ab2, mn2 = np.array(rows, float).T
    for i, (name, (_, layers)) in enumerate(SOUNDINGS.items()):
        rng = np.random.default_rng(i + 12)
        rho = LayeredEarth(*layers).response(ab2, mn2=mn2)
        rho *= np.select([mn2 == 0.5, mn2 == 2], [0.96, 1.0], 1.03)
        rho *= 1 + 0.015 * rng.standard_normal(len(rho))
        places = np.column_stack([-ab2, ab2, -mn2, mn2])
        write_syscal(
            f"{name}.bin", places, rho, f"2026-04-15 {9 + i:02d}:10:00"
        )
    write_gps(
        "soundings_gps.txt",
        [
            (name, *locate(*place))
            for name, (place, _) in SOUNDINGS.items()
        ],
    )


def read_lines():
    """Return each line with the coordinates of its stations."""
    lines = {}
    for name in LINES:
        line = wx.read_erp(DATA / f"{name}.bin")
        points = wx.read_waypoints(DATA / f"{name}_gps.txt")
        for axis in ("easting", "northing"):
            line[axis] = np.interp(
                line["station"], points["distance"], points[axis]
            )
        lines[name] = line
    return lines


def find_lows(lines):
    """Return the lows of the page: line, station, x and y."""
    wanted = {
        "L1": [(0, 170)],
        "L2": [(0, 170)],
        "T1": [(0, 110), (110, 170)],
        "T2": [(0, 90), (90, 170)],
    }
    rows = []
    for name, ranges in wanted.items():
        for first, last in ranges:
            line = lines[name]
            part = line[line["station"].between(first, last)]
            rows.append(part.loc[part["resistivity"].idxmin()])
            rows[-1]["line"] = name
    return pd.DataFrame(rows)


def plot_lines(axes, lines, lows):
    for ax, (name, line) in zip(axes, lines.items(), strict=True):
        ax.plot(line["station"], line["resistivity"], "-o", color=BLUE)
        for low in lows[lows["line"] == name].itertuples():
            ax.annotate(
                f"{low.station:.0f} m",
                (low.station, low.resistivity),
                (0, -15),
                textcoords="offset points",
                ha="center",
                color=ORANGE,
                weight="bold",
            )
        ax.set_title(name, loc="left", weight="bold")
        ax.set_ylim(bottom=0)
        ax.set(xlabel="Station (m)")
        clean(ax)
        ax.set_ylabel("Apparent resistivity (ohm.m)")


def plot_plan(ax, lines, lows):
    """Draw the lines, the two fractures and the soundings."""
    for name, line in lines.items():
        ax.plot(line["easting"], line["northing"], color="#9aa0a6")
        first = line.iloc[0]
        ax.annotate(
            name,
            (first["easting"], first["northing"]),
            (6, -8) if name[0] == "T" else (-4, -12),
            textcoords="offset points",
            ha="left" if name[0] == "T" else "right",
            color="#6b7075",
        )
    place = lows[["easting", "northing"]].to_numpy()
    for (one, two), color in (((0, 1), BLUE), ((2, 4), GREEN)):
        start, way = place[one], place[two] - place[one]
        ends = np.array([start - 0.9 * way, start + 1.9 * way])
        ax.plot(*ends.T, color=color, lw=9, alpha=0.3)
        ax.plot(*ends.T, color=color, lw=1.6)
    ax.scatter(
        *place.T, s=60, color=ORANGE, edgecolor="white", zorder=4
    )
    points = wx.read_waypoints(DATA / "soundings_gps.txt")
    for point in points.itertuples():
        ax.plot(
            *(point.easting, point.northing),
            "^",
            ms=10,
            mfc="white",
            mec=INK,
            zorder=5,
        )
        ax.annotate(
            point.name,
            (point.easting, point.northing),
            (9, 6),
            textcoords="offset points",
            weight="bold",
            bbox={"fc": "white", "ec": "none", "pad": 1, "alpha": 0.8},
        )
    ax.set(xlabel="Easting (m)", ylabel="Northing (m)", aspect="equal")
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    clean(ax)


def fit():
    return {
        name: wx.VerticalSounding(n_layers=3).fit(DATA / f"{name}.bin")
        for name in SOUNDINGS
    }


def plot_layers(ax, models):
    paints = ("#d9c39a", "#a9c4d8")
    for i, model in enumerate(models.values()):
        depth = [0, *model.depth_, 45]
        rock = model.resistivity_[-1]
        kinds = [
            (paints[0], "dry cover"),
            (paints[1], "weathered zone"),
            ("#7fa99b", "fractured rock")
            if rock < 400
            else ("#8a8580", "hard rock"),
        ]
        for top, end, (paint, _), rho in zip(
            *(depth[:-1], depth[1:], kinds, model.resistivity_),
            strict=True,
        ):
            ax.bar(
                i,
                end - top,
                bottom=top,
                width=0.66,
                color=paint,
                edgecolor="white",
            )
            if end - top > 3:
                ax.text(
                    i,
                    (top + end) / 2,
                    f"{rho:.0f} ohm.m",
                    ha="center",
                    va="center",
                    fontsize="small",
                )
    for paint, kind in (
        (paints[0], "dry cover"),
        (paints[1], "weathered zone"),
        ("#7fa99b", "fractured rock"),
        ("#8a8580", "harder rock"),
    ):
        ax.bar(0, 0, color=paint, label=kind)
    ax.set_xticks(range(len(models)), models)
    ax.set(ylabel="Depth (m)", ylim=(45, 0))
    ax.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.07),
        ncols=2,
    )
    clean(ax)


def draw():
    IMAGES.mkdir(parents=True, exist_ok=True)
    lines = read_lines()
    lows = find_lows(lines)
    models = fit()
    print(lows)
    figure, axes = plt.subplots(
        2, 2, figsize=(11, 6.4), sharex=True, layout="constrained"
    )
    plot_lines(axes.ravel(), lines, lows)
    save(figure, "lines.png")
    figure, ax = plt.subplots(figsize=(7, 6))
    plot_plan(ax, lines, lows)
    save(figure, "plan.png")
    figure, ax = plt.subplots(figsize=(6.5, 5))
    plot_layers(ax, models)
    save(figure, "layers.png")
    figure, axes = plt.subplots(
        1, 3, figsize=(15, 4.9), layout="constrained"
    )
    for i, (name, line) in enumerate(lines.items()):
        axes[0].plot(
            line["station"],
            line["resistivity"],
            color=(BLUE, GREEN, ORANGE, VIOLET)[i],
            label=name,
        )
    axes[0].legend(frameon=False, ncols=2)
    axes[0].set(
        xlabel="Station (m)",
        ylabel="Apparent resistivity (ohm.m)",
        ylim=(0, None),
    )
    clean(axes[0])
    plot_plan(axes[1], lines, lows)
    plot_layers(axes[2], models)
    titles = "Four lines", "Two fractures", "Three soundings"
    for ax, title in zip(axes, titles, strict=True):
        ax.set_title(title, loc="left", weight="bold")
    save(figure, "overview.png")


def draw_sbc():
    """Open the soundings and the lines in SBC."""
    import generate_app_figures as app

    app.FOLDER = IMAGES
    app.make_app()
    window = app.open_window(1280, 760)
    names = [*LINES, *SOUNDINGS]
    window.open_paths([str(DATA / f"{n}.bin") for n in names])
    app.invert(window, window.invert_all)
    app.keep(window, "sbc")
    app.close(window)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    for name in sys.argv[1:] or ["write"]:
        globals()[name]()
