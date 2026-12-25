"""Write the files of the Syscal tutorial, and draw its figures.

The ground is simulated. The files have the exact format of the
instrument, of WinSev and of a Garmin GPS.
"""

import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress

import watex as wx
from watex.forward import LayeredEarth
from watex.io._syscal import _RECORD
from watex.survey import ElectricalSurvey

HERE = "field_files"
SOURCE = Path(__file__).parents[1] / "source"
DATA = SOURCE / "user_guide" / "tutorials" / HERE / "data"
IMAGES = SOURCE / "images" / "tutorials" / HERE
# The fracture crosses the three lines, and the ground of the map.
FRACTURE = {"L1": 190, "L2": 205, "L3": 220}
FIRST_DAY = pd.Timestamp("1899-12-30")
INK = "#52514e"
BLUE, ORANGE, GREEN = "#15458f", "#e8710a", "#1baf7a"


def factor(x, y):
    """Return the geometric factor of A, B, M and N."""
    p = np.stack([x, y], axis=-1)

    def near(i, j):
        return 1 / np.linalg.norm(p[:, i] - p[:, j], axis=1)

    total = near(0, 2) - near(1, 2) - near(0, 3) + near(1, 3)
    return 2 * np.pi / total


def write_syscal(name, places, rho, start, *, y=None, array=4, bad=()):
    """Write a file as a Syscal Pro does."""
    rng = np.random.default_rng(len(name) + len(rho))
    x = np.asarray(places, float)
    y = np.zeros_like(x) if y is None else y
    n = len(x)
    data = np.zeros(n, _RECORD)
    data["array"], data["_0"] = array, 3
    data["time"], data["delay"], data["_1"] = 500, 240, (1, 0)
    data["x"], data["y"], data["name"] = x, y, b"not used  "
    current = rng.uniform(80, 320, n).round(2)
    data["current"], data["resistivity"] = current, rho
    data["voltage"] = rho / factor(x, y) * current
    data["sp"] = rng.normal(0, 20, n).round(2)
    data["deviation"] = rng.uniform(0.02, 0.9, n).round(2)
    for row, voltage, deviation in bad:
        data["voltage"][row] = voltage
        data["deviation"][row] = deviation
        size = factor(x, y)[row] * voltage / current[row]
        data["resistivity"][row] = abs(size)
    data["stack"] = 3
    data["contact"] = rng.uniform(1, 9, n).round(2)
    start = pd.Timestamp(start)
    seconds = 75.0 * np.arange(n)
    data["date"] = (start - FIRST_DAY) / pd.Timedelta(days=1)
    data["date"] += seconds / 86400
    header = (
        b"\0\0\x02\0" + f"SYSCAL Pro at {start:%d/%m/%Y %X}".encode()
    )
    raw = header.ljust(1029, b"\0") + data.tobytes()
    (DATA / name).write_bytes(raw)


def write_gps(name, points):
    """Write points as Garmin MapSource does."""
    rows = [
        "Grid\tUTM",
        "Datum\tWGS 84",
        "",
        "Header\tName\tDescription\tType\tPosition\tAltitude",
        "",
    ]
    rows += [
        f"Waypoint\t{title}\t\tUser Waypoint\t30 N {x:.0f} {y:.0f}"
        f"\t{z:.0f} m"
        for title, x, y, z in points
    ]
    text = "\r\n".join([*rows, ""])
    (DATA / name).write_text(text, newline="")


def locate(station, line):
    """Return the invented place of a station: x, y and elevation."""
    angle = np.radians(35)
    x = 400000 + station * np.cos(angle) - line * np.sin(angle)
    y = 800000 + station * np.sin(angle) + line * np.cos(angle)
    return x, y, 310 + 6 * np.exp(-(((station - 90) / 60) ** 2))


def write_profiles():
    """Three profiles, AB = 200 m and MN = 20 m, every 10 m."""
    x = np.arange(100, 301, 10.0)
    places = np.column_stack([x - 100, x + 100, x - 10, x + 10])
    for i, (name, center) in enumerate(FRACTURE.items()):
        table = pd.DataFrame(places, columns=[*"abmn"])
        survey = ElectricalSurvey(table)
        mesh = wx.Mesh2D.from_survey(survey, cells=2, depth=120)
        rho = mesh.fill(1400)
        rho[mesh.box(x=(-np.inf, np.inf), depth=(0, 2))] = 420
        rho[mesh.box(x=(-np.inf, np.inf), depth=(2, 11))] = 110
        half = 15 - 3 * i
        wide = center - half, center + half
        rho[mesh.box(x=wide, depth=(2, 22))] = 70
        deep = center - 8, center + 8
        rho[mesh.box(x=deep, depth=(22, 90))] = 130 + 90 * i
        found = wx.Ground2D(mesh, rho).simulate(
            survey, noise=0.025, random_state=i
        )
        values = found.data["resistivity"].to_numpy()
        bad = [(3, -0.41, 38.0)] if name == "L1" else ()
        start = f"2026-02-10 {8 + 2 * i:02d}:15:00"
        write_syscal(f"{name}.bin", places, values, start, bad=bad)
        stations = np.arange(0, 401, 20.0)
        write_gps(
            f"{name}_gps.txt",
            [
                (f"{name}-{s:.0f}", *locate(s, 40 * i))
                for s in stations
            ],
        )


def write_sounding():
    """One sounding on the fracture of L1, with its WinSev file."""
    rows = [(a, 0.5) for a in (1.5, 2, 3, 4, 6, 8, 10, 15, 20)]
    rows += [(a, 2) for a in (15, 20, 30, 40, 50, 60)]
    rows += [(a, 10) for a in (50, 60, 80, 100, 130, 160)]
    ab2, mn2 = np.array(rows, float).T
    layers = [420, 70, 1100], [2, 20]
    rng = np.random.default_rng(4)
    ground = LayeredEarth(*layers)
    rho = ground.response(ab2, mn2=mn2)
    # The small MN sees a wet place beside the electrodes.
    rho *= np.select([mn2 == 0.5, mn2 == 2], [0.94, 1.0], 1.03)
    rho *= 1 + 0.015 * rng.standard_normal(len(rho))
    places = np.column_stack([-ab2, ab2, -mn2, mn2])
    write_syscal("SE1.bin", places, rho, "2026-02-11 09:05:00")
    text = [f"{len(rho)}.5"]
    text += [
        f"{a * 10:.0f},{r * 100:.0f},{m * 100:.0f},4000,0,100"
        for a, m, r in zip(ab2, mn2, rho, strict=True)
    ]
    text += ["0,0,0,0,0,0"] * (43 - len(rho))
    text += ["42000,200,0", "7000,2000,200", "110000,0,2200"]
    text += ["0,0,0"] * 17 + ['"0"'] * 7
    (DATA / "SE1.ws3").write_text("\r\n".join(text), newline="")


def write_map():
    """Five gradient lines. This map is drawn, not computed."""
    x = np.arange(-95, 96, 10.0)
    rng = np.random.default_rng(8)
    for i, y in enumerate((-80, -40, 0, 40, 80)):
        low = np.exp(-(((x + 5 - 0.4 * y) / 16) ** 2))
        rho = 1250 * (1 - (0.72 - 0.0012 * y) * low)
        rho *= 1 + 0.05 * rng.standard_normal(len(x))
        places = np.column_stack(
            [np.full(20, 200), np.full(20, -200), x - 5, x + 5]
        )
        beside = np.zeros((20, 4))
        beside[:, 2:] = y
        write_syscal(
            f"G{y}.bin",
            places,
            rho,
            f"2026-02-12 {8 + i:02d}:30:00",
            y=beside,
            array=3,
        )


def save(figure, name):
    """Save a figure where the page looks for it."""
    IMAGES.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(IMAGES / name, dpi=150, bbox_inches="tight")
    plt.close(figure)


def clean(ax):
    """Remove the frame that carries no information."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=INK)


def plot_profiles(ax):
    """Draw the three lines, and the wrong reading of L1."""
    for i, (name, color) in enumerate(
        zip(FRACTURE, (BLUE, GREEN, "#8f7fd6"), strict=True)
    ):
        field = wx.read_syscal(DATA / f"{name}.bin", max_deviation=5)
        line = wx.read_erp(field)
        x, rho = line["station"], line["resistivity"]
        ax.plot(x, rho, "-o", color=color, ms=4, lw=1.8, label=name)
        low = rho.idxmin()
        ax.annotate(
            f"{x[low]:.0f} m",
            (x[low], rho[low]),
            xytext=((-4, 0, 4)[i], -15),
            textcoords="offset points",
            ha=("right", "center", "left")[i],
            color=color,
            weight="bold",
        )
    raw = wx.read_erp(DATA / "L1.bin").set_index("station")
    ax.plot(
        130,
        raw.loc[130, "resistivity"],
        "x",
        color=ORANGE,
        ms=9,
        mew=3,
    )
    ax.annotate(
        "wrong reading, 4 ohm.m",
        (130, raw.loc[130, "resistivity"]),
        xytext=(10, -2),
        textcoords="offset points",
        color=ORANGE,
    )
    ax.set(
        xlabel="Station (m)",
        ylabel="Apparent resistivity (ohm.m)",
        ylim=(-30, 790),
    )
    ax.legend(frameon=False, loc="upper right", ncols=3)
    clean(ax)


def plot_curve(ax, ves):
    table = wx.read_ves(DATA / "SE1.bin")
    for (mn2, part), color in zip(
        table.groupby("mn2"), (GREEN, BLUE, "#8f7fd6"), strict=True
    ):
        ax.plot(
            part["ab2"],
            part["resistivity"],
            "o",
            color=color,
            label=f"MN/2 = {mn2:g} m",
        )
    x = np.linspace(1.5, 160, 300)
    ground = LayeredEarth(ves.resistivity_, ves.thickness_)
    ax.plot(x, ground.response(x), color=INK, lw=1.4, label="Model")
    ax.set_yscale("log")
    ax.set(xlabel="AB/2 (m)", ylabel="Apparent resistivity (ohm.m)")
    ax.grid(which="major", color="#d5d3cc", lw=0.8)
    ax.grid(which="minor", color="#eceae4", lw=0.6)
    ax.legend(frameon=False, loc="lower right")
    clean(ax)


def plot_layers(ax, ves):
    winsev = [420, 70, 1100], [2, 20]
    for (rho, thick), color, label, style in (
        ((ves.resistivity_, ves.thickness_), BLUE, "WATex", "-"),
        (winsev, ORANGE, "WinSev", "--"),
    ):
        limits = np.cumsum(thick)
        depth = np.r_[0, np.repeat(limits, 2), 40]
        ax.plot(
            np.repeat(rho, 2),
            depth,
            style,
            color=color,
            label=label,
            lw=2,
        )
    ax.set_xscale("log")
    ax.set(
        xlabel="Resistivity (ohm.m)", ylabel="Depth (m)", ylim=(40, 0)
    )
    ax.legend(frameon=False, loc="lower left")
    clean(ax)


def fit_sounding():
    table = wx.read_ves(DATA / "SE1.bin")
    return wx.VerticalSounding(n_layers=3).fit(table)


def plot_map(ax):
    files = [DATA / f"G{y}.bin" for y in (-80, -40, 0, 40, 80)]
    wx.ResistivityMap().fit(wx.read_gradient(files)).plot(ax)
    ax.plot(*(0, -5), "*", ms=17, color="white", mec="black", zorder=9)


def draw():
    """Draw the figures of the pages."""
    figure, ax = plt.subplots(figsize=(8, 4))
    plot_profiles(ax)
    save(figure, "profiles.png")
    ves = fit_sounding()
    figure, axes = plt.subplots(
        1, 2, figsize=(9, 4), width_ratios=[2, 1], layout="constrained"
    )
    plot_curve(axes[0], ves)
    plot_layers(axes[1], ves)
    save(figure, "sounding.png")
    figure, ax = plt.subplots(figsize=(7, 5))
    plot_map(ax)
    save(figure, "map.png")
    figure, axes = plt.subplots(
        1, 3, figsize=(15, 4.4), layout="constrained"
    )
    plot_profiles(axes[0])
    plot_curve(axes[1], ves)
    plot_map(axes[2])
    for ax, title in zip(
        axes,
        ("Profiles", "Sounding at 190 m of L1", "Map"),
        strict=True,
    ):
        ax.set_title(title, loc="left", weight="bold")
    save(figure, "overview.png")


def draw_sbc():
    """Open the files in SBC, and keep a picture of its window."""
    import generate_app_figures as app

    app.FOLDER = IMAGES
    app.make_app()
    window = app.open_window(1280, 760)
    names = ["L1", "L2", "L3", "SE1", "G-80", "G-40", "G0", "G40"]
    files = [str(DATA / f"{name}.bin") for name in [*names, "G80"]]
    window.open_paths(files)
    app.settle(700)
    app.keep(window, "sbc")
    app.close(window)


def write():
    DATA.mkdir(parents=True, exist_ok=True)
    write_profiles()
    write_sounding()
    write_map()


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    for step in sys.argv[1:] or ["write"]:
        globals()[step]()
