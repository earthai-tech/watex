"""Write the files of the gravel tutorial, and draw its figures.

The site is invented: gravel of an old river under clay, over rock.
The lines have the plan of the 3D survey of Marfield Quarry (Chambers
and others, 2008): 13 lines of 53 electrodes, 10 m apart.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress
from PIL import Image, ImageChops

import watex as wx
from watex.forward import VolumeSolver
from watex.mesh import Mesh3D

SOURCE = Path(__file__).parents[1] / "source"
HERE = SOURCE / "user_guide" / "tutorials" / "gravel"
IMAGES = SOURCE / "images" / "tutorials" / "gravel"
DATA = HERE / "data"
EAST, NORTH = 250000.0, 610000.0
COUNT, UNIT, LINES, APART = 53, 5.0, 13, 10.0
HOLES = {
    "B1": (25, 60),
    "B2": (60, 130),
    "B3": (95, 200),
    "B4": (100, 40),
}


def find_ground(east, north):
    """Return the elevation (m)."""
    hill = 2.2 * np.exp(
        -((east - 85) ** 2 + (north - 190) ** 2) / (2 * 55**2)
    )
    low = 1.2 * np.exp(
        -((east - 30) ** 2 + (north - 70) ** 2) / (2 * 40**2)
    )
    return 101 - 0.018 * north + hill - low


def find_clay(east, north):
    """Return the thickness of the clay (m)."""
    away = ((east - 60) ** 2 + (north - 150) ** 2) / (2 * 28**2)
    wave = 1.6 * np.sin(east / 27 + 0.6) * np.cos(north / 41)
    return 3.2 + wave + 1.8 * np.exp(-away)


def find_gravel(east, north):
    """Return the thickness of the gravel, more in the river (m)."""
    river = 62 + 22 * np.sin(north / 75)
    return 4.5 + 12 * np.exp(-(((east - river) / 27) ** 2))


def find_resistivity(east, north, depth):
    patch = 1 + 0.55 * np.sin(east / 13 + north / 31) * np.cos(
        north / 19 - east / 40
    )
    gravel = 1300 * (1 + 0.25 * np.sin(east / 35) * np.cos(north / 50))
    top = find_clay(east, north)
    bottom = top + find_gravel(east, north)
    return np.select(
        [depth < top, depth < bottom, depth < bottom + 5],
        [95 * patch, gravel, 260],
        90,
    )


def write():
    """Measure the site with finer cells than the inversion has."""
    DATA.mkdir(parents=True, exist_ok=True)
    plan = wx.make_survey(
        "dipole_dipole",
        n_electrodes=COUNT,
        spacing=UNIT,
        dipoles=range(1, 5),
        separations=range(1, 7),
    )
    x = plan.electrodes["x"].to_numpy()
    east = APART * np.arange(LINES)
    place = np.array([(n, e) for e in east for n in x])
    one = plan.data[list("abmn")].to_numpy()
    mesh = Mesh3D.from_places(place, (UNIT / 3, UNIT / 2), 45)
    north, across = np.meshgrid(mesh.along, mesh.across, indexing="ij")
    ends = x[-1], east[-1]
    mesh = mesh.with_elevation(
        find_ground(across.clip(0, ends[1]), north.clip(0, ends[0]))
    )
    along, across, depth = mesh.centers.T
    rho = find_resistivity(
        across.clip(0, ends[1]), along.clip(0, ends[0]), depth
    )
    solver = VolumeSolver(
        mesh,
        place,
        np.repeat(range(LINES), COUNT),
        np.vstack([one + i * COUNT for i in range(LINES)]),
    )
    voltage = solver.measure(rho).reshape(LINES, -1)
    rng = np.random.default_rng(12)
    voltage *= 1 + 0.02 * rng.standard_normal(voltage.shape)
    # An electrode with a bad contact, as in any survey.
    bad = (one == 17).any(axis=1)
    voltage[4, bad] *= rng.uniform(0.4, 2.2, bad.sum())
    rows = []
    for i, some in enumerate(voltage):
        name = f"L{i + 1:02d}"
        table = pd.DataFrame(x[one], columns=list("abmn")).astype(int)
        table["resistance"] = [f"{v:.5g}" for v in some]
        table.to_csv(DATA / f"{name}.csv", index=False)
        rows.append(
            pd.DataFrame(
                {
                    "line": name,
                    "x": x,
                    "easting": EAST + east[i],
                    "northing": NORTH + x,
                    "elevation": find_ground(east[i], x).round(2),
                }
            )
        )
    pd.concat(rows).to_csv(DATA / "electrodes.csv", index=False)
    holes = [
        (
            name,
            EAST + e,
            NORTH + n,
            round(find_clay(e, n), 1),
            round(find_clay(e, n) + find_gravel(e, n), 1),
        )
        for name, (e, n) in HOLES.items()
    ]
    pd.DataFrame(
        holes, columns=["name", "easting", "northing", "top", "base"]
    ).to_csv(DATA / "boreholes.csv", index=False)


def read_lines(names=None):
    places = pd.read_csv(DATA / "electrodes.csv")
    lines = {}
    for name, path in places.groupby("line"):
        if names is None or name in names:
            lines[name] = (wx.read_ert(DATA / f"{name}.csv"), path)
    return places, lines


def save(ax, name):
    figure = getattr(ax, "figure", ax)
    dress(figure)
    figure.savefig(IMAGES / name, dpi=150)
    plt.close(figure)
    # The axes in 3D leave much white around the block.
    with Image.open(IMAGES / name) as picture:
        picture = picture.convert("RGB")
    box = ImageChops.invert(picture).getbbox()
    box = np.array(box) + [-20, -20, 20, 20]
    picture.crop(tuple(int(v) for v in box)).save(IMAGES / name)


def draw():
    """Draw the figures, and print what the pages say."""
    IMAGES.mkdir(parents=True, exist_ok=True)
    places, lines = read_lines()
    model = wx.ERT3D(style="blocky", verbose=2).fit(
        lines, topography=places
    )
    print(model.summary(), model.lines_.round(1), sep="\n")
    block = model.block_
    print(block, model.fit_log_)
    levels = [40, 60, 90, 130, 190, 280, 400, 580, 850]
    ax = block.plot(levels=levels)
    save(ax, "block.png")
    save(block.plot(levels=levels, view=(24, 125)), "behind.png")
    holes = pd.read_csv(DATA / "boreholes.csv")
    east, north = np.meshgrid(
        block.easting - EAST, block.northing - NORTH
    )
    print(
        "true volume",
        find_gravel(east, north).sum() * block.cell[0] ** 2,
        "true cover",
        find_clay(east, north).mean(),
    )
    rule = wx.TargetBodies(
        resistivity=(400, None), density=1.9, min_volume=5000
    )
    for some in (None, holes):
        found = rule.fit(block, boreholes=some)
        print(found.summary(), found.bodies_.T, found.boreholes_)
    save(found.plot(fence=False), "gravel.png")
    return model, found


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
    window.item.depth = 34.0
    app.invert(window)
    app.settle(900)
    app.keep(window, "sbc")
    app.close(window)


if __name__ == "__main__":
    {"write": write, "draw": draw, "sbc": draw_sbc}[sys.argv[1]]()
