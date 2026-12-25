"""Write the files of the tutorial on water and clay, and draw it.

The site is invented: weathered rock over granite, with two hollows
of the same resistivity. One is full of clay, the other of sand and
broken rock with water. A Schlumberger line measured the resistivity
and the standard induced polarization.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress
from PIL import Image, ImageChops, ImageOps

import watex as wx

SOURCE = Path(__file__).parents[1] / "source"
HERE = SOURCE / "user_guide" / "tutorials" / "ip_water"
IMAGES = SOURCE / "images" / "tutorials" / "ip_water"
DATA = HERE / "data"
COUNT, UNIT = 48, 10.0
#: From and to on the line, then down to (m).
CLAY, SAND = (110, 185, 30), (300, 355, 40)


def write():
    """Measure the line, with a bad contact and some spikes."""
    DATA.mkdir(parents=True, exist_ok=True)
    x = np.arange(COUNT) * UNIT
    level = (
        312
        + 9 * np.exp(-(((x - 230) / 70) ** 2))
        - 4 * np.exp(-(((x - 330) / 50) ** 2))
    )
    surface = pd.DataFrame({"x": x, "elevation": level.round(2)})
    flat = wx.make_survey(
        "schlumberger", n_electrodes=COUNT, spacing=UNIT
    )
    plan = wx.ElectricalSurvey(flat.to_frame(), topography=surface)
    mesh = wx.Mesh2D.from_survey(plan)
    rho, m = mesh.fill(900), mesh.fill(3)
    cover = mesh.box(depth=(0, 12))
    rho[cover], m[cover] = 160, 6
    for (start, stop, base), values in (
        (CLAY, (42, 30)),
        (SAND, (48, 4)),
    ):
        zone = mesh.box(x=(start, stop), depth=(6, base))
        rho[zone], m[zone] = values
    ground = wx.Ground2D(mesh, rho, chargeability=m)
    table = ground.simulate(
        plan, noise=0.02, random_state=0
    ).to_frame()
    rng = np.random.default_rng(3)
    places = table[list("abmn")].to_numpy()
    bad = np.isclose(places, 250).any(axis=1)
    table.loc[bad, "resistance"] *= rng.uniform(0.6, 1.6, bad.sum())
    table.loc[bad, "chargeability"] += rng.normal(0, 12, bad.sum())
    spikes = rng.choice(np.flatnonzero(~bad), 8, replace=False)
    table.loc[table.index[spikes], "chargeability"] += 25
    out = table[list("abmn")].round().astype(int)
    out["resistance"] = [f"{v:.5g}" for v in table["resistance"]]
    out["chargeability"] = table["chargeability"].round(2)
    out.to_csv(DATA / "line.csv", index=False)
    surface.to_csv(DATA / "topography.csv", index=False)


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


def draw():
    """Draw the figures, and print what the pages say."""
    line = wx.read_ert(
        DATA / "line.csv",
        topography=pd.read_csv(DATA / "topography.csv"),
    )
    work = wx.DataProcessor().fit(line)
    work.apply("bad_electrodes")
    work.apply("ip_spikes")
    print(len(line), work.summary())
    ip = wx.IP().fit(work.data_)
    print(ip.summary())
    section = ip.section_
    deep = section["depth"].between(10, 28)
    for start, stop, _ in (CLAY, SAND):
        zone = section[deep & section["x"].between(start, stop)]
        columns = ["resistivity", "chargeability", "normalized"]
        print(zone[columns].median().round(2).to_dict())
    with wx.option_context(section_distance="top"):
        save(ip.plot("section", title="Resistivity alone"), "ert")
        views = ["section", "ip", "normalized"]
        save(ip.plot(views, title="Line"), "ip")
        raw = wx.IP().fit(line)
        print(raw.summary())
        save(raw.plot("ip", title="Without cleaning"), "raw")


def draw_sbc():
    """Do the same work in SBC."""
    import generate_app_figures as app

    app.FOLDER = IMAGES
    app.make_app()
    window = app.open_window(1360, 1180)
    window.open_paths([str(DATA / "line.csv")])
    points = pd.read_csv(DATA / "topography.csv")
    window.set_ground(points, False)
    app.invert(window)
    app.settle(900)
    print(app.keep(window, "sbc"))
    app.close(window)


if __name__ == "__main__":
    {"write": write, "draw": draw, "sbc": draw_sbc}[sys.argv[1]]()
