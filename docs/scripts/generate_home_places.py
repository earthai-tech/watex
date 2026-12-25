"""Draw the real places and the short code of the home page.

The data of Chaling and Baohuashan are not public. Their pictures need
a folder with ``landfill.pkl`` (a fitted ``ERT3D``), ``hills.csv``,
``G2010.dat``, ``G2010_hills.csv`` and ``L22_ore.csv`` (the table of
``ore_indicators``)::

    python docs/scripts/generate_home_places.py [folder]
"""

import io
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress
from generate_home_figures import OUTPUT
from PIL import Image, ImageChops
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer

import watex as wx

#: Every picture has this size, twice the one on the page.
SIZE = (1360, 880)
#: Distance and depth of the tear (m), read on Figure 10 of the paper.
TEAR = 149, 15
TUTORIAL = OUTPUT.parents[1] / "images" / "tutorials" / "chaling"
BLUE, BROWN, INK, GREEN = "#15458f", "#9c5a10", "#10303f", "#39d353"
LOOK = {
    "font.size": 12,
    "axes.titlesize": 13,
    "axes.titlelocation": "left",
}

CODE = """\
import watex as wx

plan = wx.make_survey("dipole_dipole", n_electrodes=32, spacing=5)
mesh = wx.Mesh2D.from_survey(plan)
rho = mesh.fill(600)                            # the rock
rho[mesh.box(depth=(0, 4))] = 120               # the soil
rho[mesh.box(x=(70, 85), depth=(4, 40))] = 60   # the fracture
line = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)

ert = wx.ERT().fit(line)
print(ert.summary())
ert.plot("section")
"""


def save(picture, name):
    file = OUTPUT / f"{name}.webp"
    picture.convert("RGB").save(file, quality=88, method=6)
    print(file.name, picture.size, file.stat().st_size // 1024, "kB")


def picture_of(figure, dpi=200):
    """Return the picture of a figure, in the look of WATex."""
    dress(figure)
    memory = io.BytesIO()
    figure.savefig(memory, dpi=dpi, facecolor="white")
    plt.close(figure)
    return Image.open(memory).convert("RGB")


def new_axes(rows=1, **options):
    return plt.subplots(
        rows,
        figsize=(SIZE[0] / 200, SIZE[1] / 200),
        layout="constrained",
        **options,
    )


def draw_bagoue():
    """The flow of hidden boreholes, predicted and measured."""
    study = wx.GroundwaterExploration(
        features=["power", "magnitude", "shape", "type", "geology"],
        minimum_flow=1.0,
        random_state=0,
    ).fit(wx.datasets.load_bagoue())
    figure, ax = new_axes()
    study.plot(ax=ax)
    ax.set_title(
        "431 boreholes, each one predicted while hidden",
        loc="left",
        fontweight="bold",
    )
    ax.set(
        xlabel="Measured flow (m³/h)",
        ylabel="Predicted flow (m³/h)",
    )
    ax.grid(visible=False, which="minor")
    save(picture_of(figure), "place-bagoue")


def draw_mara():
    """The soil in the water at two bridges."""
    curve = wx.TurbidityCurve().fit(wx.datasets.load_mara_samples())
    figure, ax = new_axes()
    for name, color, text in (
        ("New Mara Bridge", BROWN, "After the grassland"),
        ("Emarti", BLUE, "After the forest"),
    ):
        river = curve.transform(wx.datasets.load_mara(name))
        rows = river[river["date"].between("2014-10-06", "2014-11-14")]
        rows = rows.set_index("date").resample("1h").mean()
        ax.plot(rows["concentration"], color=color, lw=2, label=text)
    ax.set(
        title="Soil in the water of the Mara River, in 2014",
        ylabel="Suspended matter (mg/L)",
        ylim=0,
    )
    ax.xaxis.set_major_locator(
        plt.matplotlib.dates.DayLocator((10, 25))
    )
    ax.xaxis.set_major_formatter(
        plt.matplotlib.dates.DateFormatter("%d %B")
    )
    ax.grid(color="#dee2e6", lw=0.7)
    ax.legend(frameon=False)
    save(picture_of(figure), "place-mara")


def draw_copper(folder):
    """The phase of L22, with the copper of its two boreholes."""
    from generate_tutorial_ssip import BOREHOLES, COPPER

    table = pd.read_csv(folder / "L22_ore.csv")
    table = table[table["x"].between(0, 2300)]
    grid = table.pivot(index="depth", columns="x")
    x = grid["times"].columns.to_numpy()
    ground = grid["elevation"].iloc[0] + grid.index[0]
    figure, ax = new_axes()
    drawn = ax.contourf(
        np.broadcast_to(x, grid["times"].shape),
        grid["elevation"],
        grid["times"],
        levels=np.arange(0, 3.01, 0.25),
        cmap="jet",
        extend="max",
    )
    ax.plot(x, ground, color=INK, lw=1.5)
    for name, parts in COPPER.items():
        place, bottom = BOREHOLES[name]
        top = np.interp(place, x, ground)
        ends = [top + 25, bottom]
        ax.plot([place, place], ends, color="white", lw=6)
        ax.plot([place, place], ends, color=INK, lw=2)
        for start, end in parts:
            ax.plot(
                [place, place],
                [top - start, top - end],
                color=GREEN,
                lw=6,
                solid_capstyle="butt",
                label="Copper in the boreholes",
            )
    ax.set(
        title="Polarization under the hills of Baohuashan",
        xlabel="Distance (m)",
        ylabel="Elevation (m)",
        ylim=(-800, 230),
    )
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[:1], labels[:1], loc="lower left", fontsize=11)
    figure.colorbar(
        drawn, ax=ax, label="Times the background", ticks=[0, 1, 2, 3]
    )
    save(picture_of(figure), "place-baohuashan")


def draw_landfill(folder):
    """The sections and the volume of the landfill, on white."""
    model = pickle.loads((folder / "landfill.pkl").read_bytes())
    view = wx.View3D(
        model.block_,
        topography=pd.read_csv(folder / "hills.csv"),
        levels=[3, 5, 8, 13, 20, 35, 60, 100, 200, 500, 1000],
    )
    ax = view.plot(
        "site", parts=["sections", "volume"], distances=False
    )
    for text in ax.figure.findobj(plt.matplotlib.text.Text):
        text.set_visible(False)
    whole = picture_of(ax.figure, 260)
    # Without the color scale, the north and the empty sides.
    w, h = whole.size
    part = whole.crop(
        (int(0.115 * w), int(0.07 * h), int(0.89 * w), int(0.85 * h))
    )
    white = Image.new("RGB", part.size, "white")
    part = part.crop(ImageChops.difference(part, white).getbbox())
    part.thumbnail((SIZE[0] - 60, SIZE[1] - 40))
    picture = Image.new("RGB", SIZE, "white")
    picture.paste(
        part,
        ((SIZE[0] - part.width) // 2, (SIZE[1] - part.height) // 2),
    )
    save(picture, "place-chaling-3d")


def draw_leak(folder):
    """The unusual ground of G2010, and the tear of the membrane."""
    ert = wx.ERT(max_iter=20).fit(
        folder / "G2010.dat", topography=folder / "G2010_hills.csv"
    )
    madf = wx.MADF(target="low", random_state=0).fit(ert)
    figure, ax = plt.subplots(figsize=(SIZE[0] / 200, SIZE[1] / 200))
    figure.subplots_adjust(0.095, 0.24, 0.985, 0.87)
    madf.plot(ax=ax)
    ax.set_title("Unusual ground under line G2010", loc="left")
    # The note about the electrodes says nothing to a visitor.
    for text in ax.texts:
        if text.get_text().startswith("Electrode"):
            text.set_text("Distances in metres")
    x, depth = TEAR
    top = np.interp(x, ert.mesh_.x, ert.mesh_.elevation)
    ax.plot(
        *(x, top - depth),
        marker="X",
        markersize=13,
        color="#ffb000",
        markeredgecolor=INK,
        zorder=9,
    )
    ax.annotate(
        "Torn membrane,\nfound by digging",
        (x, top - depth),
        (52, 108),
        fontsize=12,
        fontweight="bold",
        ha="center",
        arrowprops={"arrowstyle": "-", "color": INK, "shrinkB": 7},
        zorder=8,
    )
    picture = picture_of(figure)
    save(picture, "place-chaling")
    picture.save(TUTORIAL / "madf_tear.png", optimize=True)


def draw_code():
    """The short code, in colors, and the figure that it draws."""
    body = highlight(CODE, PythonLexer(), HtmlFormatter(nowrap=True))
    (OUTPUT / "short-code.html").write_text(
        f'<div class="highlight"><pre>{body}</pre></div>\n',
        encoding="utf-8",
    )
    space = {}
    exec(CODE, space)
    # Smaller, so that its words are readable beside the code.
    figure = plt.gcf()
    figure.set_size_inches(6.6, 3.3)
    save(picture_of(figure), "short-code")


def main():
    with plt.rc_context(LOOK):
        draw_bagoue()
        draw_mara()
        if len(sys.argv) > 1:
            folder = Path(sys.argv[1])
            draw_copper(folder)
            draw_landfill(folder)
            with plt.rc_context({"font.size": 10}):
                draw_leak(folder)
    draw_code()


if __name__ == "__main__":
    main()
