"""Write the files of the quarry tutorial, and draw its figures.

The site is invented. The files have the exact formats of the Syscal,
of a Garmin GPS and of Geosoft Oasis montaj.
"""

import struct
import sys
import warnings
import zlib

import generate_tutorial_field_files as field
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from generate_tutorial_field_files import (
    BLUE,
    INK,
    ORANGE,
    clean,
    save,
)
from scipy.interpolate import RBFInterpolator

import watex as wx
from watex.forward import LayeredEarth

HERE = "quarry"
DATA = field.SOURCE / "user_guide" / "tutorials" / HERE / "data"
IMAGES = field.SOURCE / "images" / "tutorials" / HERE
field.DATA, field.IMAGES = DATA, IMAGES
LINES = (-80, -40, 0, 40, 80)
STATIONS = np.arange(-95, 96, 10.0)
SOUNDINGS = {"SE1": (-45, 0), "SE2": (25, 0), "SE3": (75, -80)}
CRS = 32630
# The outcrop, in the axes of the lines.
OUTCROP = [
    *((-108, 28), (-104, 52), (-128, 66), (-165, 58), (-196, 30)),
    *((-205, -8), (-188, -46), (-150, -58), (-118, -40), (-104, -8)),
]


def locate(station, line):
    """Return the invented place: x, y and elevation."""
    angle = np.radians(28)
    x = 520000 + station * np.cos(angle) - line * np.sin(angle)
    y = 640000 + station * np.sin(angle) + line * np.cos(angle)
    z = 214 + 9 * np.exp(-(((station + 150) / 90) ** 2))
    return x, y, z


def find_cover(station, line):
    """Return the thickness of the soft ground over the rock (m)."""
    away = (line - 0.25 * station - 8) / 72
    along = np.maximum(station + 60, 0) / 120
    return 1.2 + 24 * (1 - np.exp(-(away**2) - along**2))


def make_ground(station, line):
    cover = float(find_cover(station, line))
    return LayeredEarth([350, 80, 7000], [0.3 * cover, 0.7 * cover])


def make_map():
    """Each station sees the layers that are under it."""
    rng = np.random.default_rng(21)
    rows = []
    for line in LINES:
        for station in STATIONS:
            ground = make_ground(station, line)
            rho = ground.response([200.0], mn2=[5.0])[0]
            x, y, z = locate(station, line)
            rows.append((line, station, x, y, z, rho))
    names = ["line", "Station", "x", "y", "z", "Rho"]
    table = pd.DataFrame(rows, columns=names)
    table["Rho"] *= np.exp(rng.normal(0, 0.05, len(table)))
    return table.round({"x": 0, "y": 0, "z": 0, "Rho": 2})


def write():
    DATA.mkdir(parents=True, exist_ok=True)
    table = make_map()
    for i, (line, rows) in enumerate(table.groupby("line")):
        x = rows["Station"].to_numpy()
        n = len(x)
        places = np.column_stack(
            [np.full(n, 200), np.full(n, -200), x - 5, x + 5]
        )
        beside = np.zeros((n, 4))
        beside[:, 2:] = line
        field.write_syscal(
            f"L{line}.bin",
            places,
            rows["Rho"].to_numpy(),
            f"2026-03-04 {8 + i:02d}:10:00",
            y=beside,
            array=3,
        )
    write_soundings()
    corners = [locate(*p) for p in OUTCROP]
    field.write_gps(
        "outcrop_gps.txt",
        [(f"A{i}", *p) for i, p in enumerate(corners, 1)],
    )
    field.write_gps(
        "soundings_gps.txt",
        [(name, *locate(*p)) for name, p in SOUNDINGS.items()],
    )
    edge = pd.DataFrame(corners, columns=["easting", "northing", "z"])
    wx.export_map(edge.round(1), DATA / "outcrop.ply")
    lines = {
        f"L{line}": rows.drop(columns="line")
        for line, rows in table.groupby("line")
    }
    write_database(DATA / "quarry.gdb", lines)
    write_grid(DATA / "quarry.grd", table)


def write_soundings():
    rows = [(a, 0.5) for a in (1.5, 2, 3, 4, 6, 8, 10, 15)]
    rows += [(a, 2) for a in (10, 15, 20, 30, 40, 50)]
    rows += [(a, 10) for a in (50, 60, 80, 100, 130)]
    ab2, mn2 = np.array(rows, float).T
    rng = np.random.default_rng(5)
    for i, (name, place) in enumerate(SOUNDINGS.items()):
        rho = make_ground(*place).response(ab2, mn2=mn2)
        rho *= np.exp(rng.normal(0, 0.02, len(rho)))
        places = np.column_stack([-ab2, ab2, -mn2, mn2])
        field.write_syscal(
            f"{name}.bin",
            places,
            rho,
            f"2026-03-05 {8 + 2 * i:02d}:20",
        )


def write_database(path, lines, packed=()):
    """Write a small database as Oasis montaj 7 does.

    ``lines`` has one table for each line. The channels in ``packed``
    are compressed: with LZRW1 for texts, and zlib for numbers.
    """
    page, n_blobs, n_users = 1024, 4, 2
    channels = list(
        dict.fromkeys(c for t in lines.values() for c in t)
    )
    n_lines, n_channels = len(lines) + 2, len(channels) + 2
    names = [*("blob",) * n_blobs, *lines, *("",) * 2]
    names += [*channels, *("",) * 2, "SUPER", ""]
    n_blocks = n_lines * n_channels
    table = bytearray(b"\0\0\0\x40\0\0" * n_blocks)
    start = 280 + len(table)
    end = start + 128 * len(names)
    first = -(-end // page)
    pages = []
    for i, rows in enumerate(lines.values()):
        for channel, values in rows.items():
            number = i * n_channels + channels.index(channel)
            block = make_block(number, values, channel in packed)
            size = -(-len(block) // page)
            struct.pack_into(
                "<IH", table, 6 * number, 1 << 31 | len(pages), size
            )
            block = block.ljust(size * page, b"\0")
            pages += [
                block[k : k + page] for k in range(0, len(block), page)
            ]
    head = [0] * 28
    head[0] = int.from_bytes(b"!CBD", "little")
    head[6], head[9] = n_channels, n_lines
    head[21:28] = [
        *(n_blobs, n_lines, n_channels, n_users),
        *(page, end, first),
    ]
    raw = struct.pack("<28i", *head).ljust(280, b"\0") + table
    for name in names:
        raw += name.encode().ljust(128, b"\0")
    path.write_bytes(raw.ljust(first * page, b"\0") + b"".join(pages))


def make_block(number, values, packed):
    if pd.api.types.is_numeric_dtype(values):
        kind = 5
        data = values.fillna(-1e32).to_numpy("<f8").tobytes()
    else:
        kind = -16
        data = values.to_numpy("S16").tobytes()
    head = b"\xcc\xcc\x00\xff" + struct.pack(
        "<5I", 1, 1, number, 1 << 31, 202 if packed else 200
    )
    shape = struct.pack("<2i", len(values), kind)
    if not packed:
        return head + struct.pack("<2d", 0, 1) + shape + data
    if kind == 5:
        method, small = 2, zlib.compress(data)
    else:
        # No repetition was looked for: 16 plain bytes in each group.
        method, small = 1, b"\xc7\xd6\xe5\xf4"
        for k in range(0, len(data), 16):
            small += b"\0\0" + data[k : k + 16]
    head += struct.pack("<3d", 0, 0, 1) + shape
    head += b"\x0f\x0e\xff\xfe\x12\x34\x56\x78"
    return (
        head
        + struct.pack("<4i", method, 0, len(data), len(small))
        + small
    )


def write_grid(path, table):
    """Write a compressed grid, made without the logarithm."""
    place = table[["x", "y"]].to_numpy()
    center, step = place.mean(axis=0), 10.0
    surface = RBFInterpolator(
        (place - center) / 100, table["Rho"], smoothing=1e-4
    )
    low = np.floor(place.min(axis=0) / step) * step
    count = np.ceil((place.max(axis=0) - low) / step).astype(int) + 1
    x, y = (low[i] + step * np.arange(count[i]) for i in (0, 1))
    every = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
    values = surface((every - center) / 100)
    far = np.linalg.norm(every[:, None] - place[None], axis=2)
    values[far.min(axis=1) > 25] = np.nan
    grid = wx.MapGrid(x, y, values.reshape(len(y), len(x)), name="Rho")
    grid.save(path)
    raw = path.read_bytes()
    small = b"\x0f\x0e\xff\xfe\x12\x34\x56\x78"
    small += struct.pack("<2i", 2, 1) + zlib.compress(raw[512:])
    head = struct.pack("<i", 1028) + raw[4:512]
    head += struct.pack("<4i", -119023417, 2, 1, count.prod())
    head += struct.pack("<qi", 540, len(small))
    path.write_bytes(head + small)


def read():
    """Return the survey, the grid, the outcrop and the soundings."""
    survey = wx.read_gradient(DATA / "quarry.gdb")
    grid = wx.make_grid(survey, crs=CRS)
    outcrop = wx.read_shapes(DATA / "outcrop.ply")
    places = wx.read_waypoints(DATA / "soundings_gps.txt")
    return survey, grid, outcrop, places


def fit_soundings():
    return {
        name: wx.VerticalSounding(n_layers=layers).fit(
            DATA / f"{name}.bin"
        )
        for name, layers in (("SE1", 2), ("SE2", 3), ("SE3", 3))
    }


def find_level():
    """Return the map value over 5 m of the ground of SE2."""
    ground = LayeredEarth([350, 80, 7000], [1.5, 3.5])
    # As in the page, to the nearest 50 ohm.m.
    return 50 * round(ground.response([200.0], mn2=[5.0])[0] / 50)


def plot_outcrop(ax, outcrop):
    x, y = outcrop["easting"], outcrop["northing"]
    ax.fill(
        *(x, y),
        facecolor="#ece7dd",
        edgecolor=INK,
        hatch="..",
        lw=1.4,
        zorder=2,
    )
    ax.annotate(
        "Outcrop",
        (x.mean(), y.mean()),
        ha="center",
        color=INK,
        weight="bold",
        bbox={"color": "white", "alpha": 0.8, "pad": 1.5},
        zorder=6,
    )


def plot_places(ax, places):
    ax.plot(
        places["easting"],
        places["northing"],
        "^",
        color="white",
        mec="black",
        ms=9,
        zorder=6,
    )
    for name, x, y in places[
        ["name", "easting", "northing"]
    ].itertuples(index=False):
        ax.annotate(
            name,
            (x, y),
            (8, 5),
            textcoords="offset points",
            weight="bold",
            bbox={"color": "white", "alpha": 0.8, "pad": 1},
            zorder=6,
        )


def finish_map(ax, outcrop, survey):
    x = np.r_[outcrop["easting"], survey["easting"]]
    y = np.r_[outcrop["northing"], survey["northing"]]
    ax.set(
        xlim=(x.min() - 15, x.max() + 15),
        ylim=(y.min() - 15, y.max() + 15),
    )


def plot_survey(ax, survey, outcrop, places):
    for line, rows in survey.groupby("line"):
        ax.plot(
            rows["easting"],
            rows["northing"],
            "-o",
            color=BLUE,
            ms=3,
            lw=1.2,
        )
        end = rows.iloc[-1]
        ax.annotate(
            f"L{line:g}",
            (end["easting"], end["northing"]),
            (4, -17),
            textcoords="offset points",
            color=BLUE,
        )
    plot_outcrop(ax, outcrop)
    plot_places(ax, places)
    ax.set(xlabel="Easting (m)", ylabel="Northing (m)", aspect="equal")
    ax.ticklabel_format(useOffset=False, style="plain")
    clean(ax)


def plot_zone(ax, survey, grid, outcrop, places, level):
    grid.plot(ax, label="Resistivity (ohm.m)")
    # The scale of the grid would lie over the outcrop.
    ax.lines[-1].remove()
    next(t for t in ax.texts if t.get_text().endswith(" m")).remove()
    ax.plot(
        *(survey["easting"], survey["northing"]),
        ".",
        color="black",
        ms=2,
        zorder=4,
    )
    for _, ring in grid.outline(level).groupby(["shape", "part"]):
        ax.plot(ring["easting"], ring["northing"], color="white", lw=4)
        ax.plot(ring["easting"], ring["northing"], color=ORANGE, lw=2)
    plot_outcrop(ax, outcrop)
    plot_places(ax, places)
    finish_map(ax, outcrop, survey)


def plot_cover(ax, models):
    """Draw the ground under each sounding, down to 30 m."""
    paints = ("#d9c39a", "#a9c4d8", "#8a8580")
    names = ("dry ground", "wet weathered ground", "hard rock")
    for i, model in enumerate(models.values()):
        depth = [0, *model.depth_, 32]
        kinds = (0, 1, 2) if len(depth) == 4 else (1, 2)
        for top, end, kind in zip(
            depth[:-1], depth[1:], kinds, strict=True
        ):
            ax.bar(
                i,
                end - top,
                bottom=top,
                width=0.6,
                color=paints[kind],
                edgecolor="white",
                label=names[kind] if i == 1 else None,
            )
        ax.annotate(
            f"{model.depth_[-1]:.0f} m",
            (i, model.depth_[-1]),
            (0, -11),
            textcoords="offset points",
            ha="center",
            color="white",
            weight="bold",
        )
    ax.set_xticks(range(len(models)), models)
    ax.set(ylabel="Depth (m)", ylim=(32, 0))
    ax.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.08),
        ncols=3,
        columnspacing=1,
        handlelength=1.2,
    )
    clean(ax)


def draw():
    """Draw the figures of the pages."""
    survey, grid, outcrop, places = read()
    level = find_level()
    models = fit_soundings()
    figure, ax = plt.subplots(figsize=(7.5, 5))
    plot_survey(ax, survey, outcrop, places)
    save(figure, "survey.png")
    figure, axes = plt.subplots(
        1, 2, figsize=(13, 4.8), layout="constrained"
    )
    old = wx.read_grid(DATA / "quarry.grd", name="resistivity")
    for ax, shown, title in zip(
        axes, (old, grid), ("Geosoft grid", "WATex grid"), strict=True
    ):
        shown.plot(ax, label="Resistivity (ohm.m)")
        ax.set_title(title, loc="left", weight="bold")
    save(figure, "grids.png")
    figure, ax = plt.subplots(figsize=(6.4, 4.2))
    plot_cover(ax, models)
    save(figure, "soundings.png")
    figure, ax = plt.subplots(figsize=(8.5, 5.4))
    plot_zone(ax, survey, grid, outcrop, places, level)
    save(figure, "zone.png")
    figure, axes = plt.subplots(
        *(1, 3),
        figsize=(17, 4.6),
        width_ratios=[1.1, 0.75, 1.3],
        layout="constrained",
    )
    plot_survey(axes[0], survey, outcrop, places)
    plot_cover(axes[1], models)
    plot_zone(axes[2], survey, grid, outcrop, places, level)
    for ax, title in zip(
        axes,
        (
            "The survey",
            "The ground above the rock",
            "The rock near the surface",
        ),
        strict=True,
    ):
        ax.set_title(title, loc="left", weight="bold")
    save(figure, "overview.png")


def draw_sbc():
    """Open the database and the soundings in SBC."""
    import generate_app_figures as app

    app.FOLDER = IMAGES
    app.make_app()
    window = app.open_window(1280, 760)
    names = ["SE1.bin", "SE2.bin", "SE3.bin", "quarry.gdb"]
    window.open_paths([str(DATA / name) for name in names])
    app.settle(700)
    app.keep(window, "sbc")
    app.close(window)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    for name in sys.argv[1:] or ["write"]:
        globals()[name]()
