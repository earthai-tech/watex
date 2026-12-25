"""Write the files of the ore tutorial, and draw its figures.

The site is invented: disseminated sulfide in a dipping zone, beside
a graphite schist, under a weathered cover. The lines measured a
standard induced polarization, in the time domain.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress
from PIL import Image, ImageChops, ImageOps

import watex as wx
from watex.forward import VolumeSolver
from watex.mesh import Mesh3D

SOURCE = Path(__file__).parents[1] / "source"
HERE = SOURCE / "user_guide" / "tutorials" / "ore"
IMAGES = SOURCE / "images" / "tutorials" / "ore"
DATA = HERE / "data"
EAST, NORTH = 410000.0, 780000.0
COUNT, UNIT, LINES, APART = 32, 20.0, 9, 40.0
#: Middle of the top of the ore, and what it is made of.
ORE_EAST, ORE_TOP, ORE_BASE, DIP = 270.0, 28.0, 150.0, 60.0
THICK, SOUTH_END, NORTH_END = 45.0, 70.0, 260.0


def find_ground(east, north):
    """Return the elevation (m)."""
    hill = 32 * np.exp(
        -(((east - 330) / 150) ** 2) - ((north - 170) / 190) ** 2
    )
    return 240 + hill - 0.02 * east


def find_cover(east, north):
    """Return the thickness of the weathered cover (m)."""
    return 12 + 5 * np.sin(east / 70) * np.cos(north / 90)


def is_ore(east, north, depth):
    """Return the cells of the ore. It goes down to the east."""
    slope = np.tan(np.radians(DIP))
    middle = ORE_EAST + (depth - ORE_TOP) / slope
    wide = THICK / np.sin(np.radians(DIP)) / 2
    return (
        (np.abs(east - middle) < wide)
        & (depth > ORE_TOP)
        & (depth < ORE_BASE)
        & (north > SOUTH_END)
        & (north < NORTH_END)
    )


def is_graphite(east, north, depth):
    """Return the cells of the schist, a body without ore."""
    return (
        (np.abs(east - 500) < 28)
        & (depth > 18)
        & (depth < 90)
        & (north > 190)
    )


def find_ore(east, north, depth):
    """Return the resistivity (ohm.m) and the chargeability (mV/V)."""
    patch = 1 + 0.2 * np.sin(east / 45 + north / 60)
    zones = [
        depth < find_cover(east, north),
        is_graphite(east, north, depth),
        is_ore(east, north, depth),
    ]
    rho = np.select(zones, [130 * patch, 40, 600], 1500 * patch)
    return rho, np.select(zones, [8, 45, 70], 5)


def write():
    """Measure the site with finer cells than the inversion has."""
    DATA.mkdir(parents=True, exist_ok=True)
    plan = wx.make_survey(
        "dipole_dipole",
        n_electrodes=COUNT,
        spacing=UNIT,
        dipoles=(1, 2, 3),
        separations=range(1, 7),
    )
    x = plan.electrodes["x"].to_numpy()
    north = APART * np.arange(LINES)
    place = np.array([(e, n) for n in north for e in x])
    one = plan.data[list("abmn")].to_numpy()
    mesh = Mesh3D.from_places(place, (UNIT / 3, UNIT / 2), 200)
    u, v = np.meshgrid(mesh.along, mesh.across, indexing="ij")
    ends = x[-1], north[-1]
    mesh = mesh.with_elevation(
        find_ground(u.clip(0, ends[0]), v.clip(0, ends[1]))
    )
    rho, m = find_ore(*mesh.centers.T)
    solver = VolumeSolver(
        mesh,
        place,
        np.repeat(range(LINES), COUNT),
        np.vstack([one + i * COUNT for i in range(LINES)]),
    )
    voltage = solver.measure(rho)
    # The voltage just after the current starts has no polarization.
    ip = 1000 * (1 - solver.measure(rho * (1 - m / 1000)) / voltage)
    voltage, ip = voltage.reshape(LINES, -1), ip.reshape(LINES, -1)
    rng = np.random.default_rng(12)
    voltage *= 1 + 0.02 * rng.standard_normal(voltage.shape)
    ip += 0.5 * rng.standard_normal(ip.shape)
    # Far from the current, the voltage is weak and the IP noisy.
    far = np.abs(voltage) < np.quantile(np.abs(voltage), 0.03)
    ip[far] += rng.normal(0, 12, far.sum())
    # An electrode with a bad contact, as in any survey.
    bad = (one == 11).any(axis=1)
    voltage[6, bad] *= rng.uniform(0.5, 1.9, bad.sum())
    ip[6, bad] += rng.normal(0, 15, bad.sum())
    rows = []
    for i in range(LINES):
        name = f"L{i + 1}"
        table = pd.DataFrame(x[one], columns=list("abmn")).astype(int)
        table["resistance"] = [f"{value:.5g}" for value in voltage[i]]
        table["chargeability"] = ip[i].round(2)
        table.to_csv(DATA / f"{name}.csv", index=False)
        rows.append(
            pd.DataFrame(
                {
                    "line": name,
                    "x": x,
                    "easting": EAST + x,
                    "northing": NORTH + north[i],
                    "elevation": find_ground(x, north[i]).round(2),
                }
            )
        )
    pd.concat(rows).to_csv(DATA / "electrodes.csv", index=False)


def read():
    """Return the lines with their topography, and their places."""
    places = pd.read_csv(DATA / "electrodes.csv")
    lines = {}
    for name, some in places.groupby("line"):
        survey = wx.read_ert(DATA / f"{name}.csv").with_topography(
            some[["x", "elevation"]]
        )
        path = some[["easting", "northing"]].iloc[[0, -1]].to_numpy()
        lines[name] = survey, path
    return lines


def clean(lines):
    """Take out the bad electrodes and the spikes of each line."""
    out = {}
    for name, (survey, path) in lines.items():
        work = wx.DataProcessor().fit(survey)
        work.apply("bad_electrodes")
        work.apply("ip_spikes")
        out[name] = work.data_, path
    return out


def save(figure, name):
    """Write a picture without the white around it."""
    figure = getattr(figure, "figure", figure)
    IMAGES.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(IMAGES / f"{name}.png", dpi=130)
    plt.close(figure)
    with Image.open(IMAGES / f"{name}.png") as picture:
        picture = ImageOps.expand(picture.convert("RGB"), 20, "white")
    box = ImageChops.invert(picture).getbbox()
    box = np.array(box) + [-20, -20, 20, 20]
    picture = picture.crop(tuple(int(v) for v in box))
    picture.quantize(256, dither=Image.Dither.NONE).save(
        IMAGES / f"{name}.png", optimize=True
    )


def drill(hole):
    """Return where a borehole meets the true ore (m along it)."""
    along = np.arange(0, 400, 0.5)
    side, dip = np.radians([hole.azimuth, hole.dip])
    x = hole.easting - EAST + along * np.cos(dip) * np.sin(side)
    y = hole.northing - NORTH + along * np.cos(dip) * np.cos(side)
    level = hole.elevation - along * np.sin(dip)
    met = along[is_ore(x, y, find_ground(x, y) - level)]
    return (met[0], met[-1]) if len(met) else None


def draw():
    """Draw the figures, and print what the pages say."""
    raw = read()
    lines = clean(raw)
    with wx.option_context(section_distance="top"):
        for name, some in (("raw", raw), ("clean", lines)):
            ip = wx.IP().fit(some["L7"][0])
            print(ip.summary())
            save(ip.plot(["section", "ip"], title="L7"), f"L7_{name}")
        kinds = ["section", "ip", "ore"]
        save(ip.plot(kinds, title="L7"), "L7_kinds")
    model = wx.IP3D().fit(lines)
    print(model.summary(), model.fit_log_)
    block = model.block_
    ore = wx.TargetBodies(
        resistivity=(150, None), chargeability=(25, None), density=2.8
    ).fit(block)
    holes = ore.plan_holes()
    print(ore.bodies_.T.round(2), holes.T.round(2), ore.fit_log_)
    for hole in holes.itertuples():
        print("true ore", drill(hole))
    good = holes[ore.bodies_["measured"] > 0.5]
    save(block.plot(name="chargeability"), "block")
    save(ore.plot(holes=good), "holes")
    down = np.arange(0.5, 160)
    x, y, z = np.meshgrid(
        np.arange(1, 620, 2), np.arange(1, 320, 2), down
    )
    true = is_ore(x, y, z).sum(axis=(0, 1)) * 4
    print("true volume", true.sum(), "to 100 m", true[:100].sum())


def draw_sbc():
    """Do the same work in SBC."""
    import generate_app_figures as app

    app.FOLDER = IMAGES
    app.make_app()
    window = app.open_window(1360, 860)
    paths = sorted(DATA.glob("L*.csv"))
    window.open_paths([str(p) for p in paths])
    window.tree.clearSelection()
    window.make_fence()
    window.set_places(DATA / "electrodes.csv")
    window.item.quantity = "chargeability"
    app.invert(window)
    app.settle(900)
    app.keep(window, "sbc")
    fence = window.item
    fence.least_ip, fence.least_resistivity = 25.0, 150.0
    fence.density = 2.8
    window.find_bodies()
    app.wait(window)
    panel = window._panel
    panel.verticalScrollBar().setValue(10000)
    app.settle(900)
    app.keep(window, "sbc_bodies")
    app.close(window)


if __name__ == "__main__":
    {"write": write, "draw": draw, "sbc": draw_sbc}[sys.argv[1]]()
