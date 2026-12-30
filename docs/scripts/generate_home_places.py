"""Draw the real places and the short code of the home page.

The data of Chaling and Baohuashan are not public. Their pictures need
a folder with ``G2010.dat``, ``G2010_hills.csv`` and ``L22_ore.csv``
(the table of ``ore_indicators``)::

    python docs/scripts/generate_home_places.py [folder]
"""

import io
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress
from generate_home_figures import OUTPUT
from matplotlib.collections import PathCollection
from PIL import Image
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer
from sklearn.model_selection import StratifiedKFold, cross_val_predict

import watex as wx

#: Every picture has this size, twice the one on the page.
SIZE = (1360, 880)
#: The same for the small pictures, which have no axes and no words.
SMALL = (640, 380)
#: Distance and depth of the tear (m), read on Figure 10 of the paper.
TEAR = 149, 15
#: Distance of the point that the tutorial proposed (m).
POINT = 175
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


def small_axes():
    """Return axes that fill a small picture."""
    figure = plt.figure(figsize=(SMALL[0] / 200, SMALL[1] / 200))
    ax = figure.add_axes((0, 0, 1, 1))
    ax.set_axis_off()
    return figure, ax


def save_small(figure, name, check=None):
    """Save the answer, then the same one with what was found."""
    for end, change in (("", None), ("-check", check)):
        if end and change is None:
            break
        if change:
            change()
        memory = io.BytesIO()
        figure.savefig(memory, dpi=200, facecolor="white")
        save(Image.open(memory), f"small-{name}{end}")
    plt.close(figure)


def save_states(figure, name, check, both=True):
    """Save a figure, then the same one with what the field showed.

    Without ``both``, only the second one is saved.
    """
    dress(figure)
    figure.canvas.draw()
    figure.set_layout_engine("none")  # Nothing moves between the two.
    for end, change in (("", None), ("-check", check)):
        if change:
            change()
            dress(figure)
        elif not both:
            continue
        memory = io.BytesIO()
        figure.savefig(memory, dpi=200, facecolor="white")
        save(Image.open(memory), f"place-{name}{end}")
    plt.close(figure)


def draw_bagoue():
    """The answer for each hidden borehole, then the wrong ones."""
    holes = wx.datasets.load_bagoue()
    enough = (holes["flow"] > 1).to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        said = cross_val_predict(
            wx.GroundwaterClassifier("svm"),
            holes[["power", "magnitude", "shape", "type", "geology"]],
            enough,
            cv=StratifiedKFold(5, shuffle=True, random_state=0),
        ).astype(bool)
    right = said == enough
    print(f"right answers: {right.sum()} of {len(right)}")
    figure, ax = new_axes()
    wide, gap = 16, 3
    x, y = np.empty(len(said)), np.empty(len(said))
    for side, group in enumerate((False, True)):
        rows = np.flatnonzero(said == group)
        # The right answers first, so that the eye can count the rest.
        rows = rows[np.argsort(~right[rows], kind="stable")]
        i = np.arange(len(rows))
        start = side * (wide + gap)
        x[rows], y[rows] = start + i % wide, i // wide
        ax.text(
            start - 0.4,
            -1.2,
            ("Less than 1 m³/h", "More than 1 m³/h")[side],
            color=(BROWN, BLUE)[side],
            fontweight="bold",
        )
    colors = np.where(said, BLUE, BROWN)
    dots = ax.scatter(x, y, s=70, c=colors, lw=1.5)
    ax.set(xlim=(-1, 2 * wide + gap), ylim=(y.max() + 1.2, -2.6))
    ax.set_aspect("equal")
    ax.set_axis_off()
    title = "431 boreholes, each one predicted while hidden"
    ax.set_title(title, fontweight="bold")

    def check():
        dots.set_facecolor(np.where(right, colors, "white"))
        dots.set_edgecolor(colors)
        ax.set_title(
            f"Measured flow: {right.sum()} answers right, "
            f"{(~right).sum()} wrong (empty circles)",
            fontweight="bold",
        )

    save_states(figure, "bagoue", check)

    figure, ax = small_axes()
    small = ax.scatter(x, y, s=17, c=colors, lw=0.8)
    ax.set(xlim=(-1.4, 2 * wide + gap + 0.4))
    # The words of the page are under the last blue circles.
    ax.set_ylim(y.max() + 2.4, -1)

    def check_small():
        small.set_facecolor(np.where(right, colors, "white"))
        small.set_edgecolor(colors)

    save_small(figure, "bagoue", check_small)


def draw_mara():
    """The soil in the water at two bridges."""
    curve = wx.TurbidityCurve().fit(wx.datasets.load_mara_samples())
    figure, ax = new_axes()
    small, frame = small_axes()
    for name, color, text in (
        ("New Mara Bridge", BROWN, "After the grassland"),
        ("Emarti", BLUE, "After the forest"),
    ):
        river = curve.transform(wx.datasets.load_mara(name))
        rows = river[river["date"].between("2014-10-06", "2014-11-14")]
        rows = rows.set_index("date").resample("1h").mean()
        ax.plot(rows["concentration"], color=color, lw=2, label=text)
        frame.fill_between(
            rows.index,
            rows["concentration"].interpolate(),
            color=color,
            lw=0,
            alpha=0.85,
        )
        frame.set_xlim(rows.index[0], rows.index[-1])
    frame.set_ylim(0, 2950)
    save_small(small, "mara")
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
    ax.set(
        title="Polarization under the hills of Baohuashan",
        xlabel="Distance (m)",
        ylabel="Elevation (m)",
        ylim=(-800, 230),
    )
    figure.colorbar(
        drawn, ax=ax, label="Times the background", ticks=[0, 1, 2, 3]
    )

    def check():
        for name, parts in COPPER.items():
            place, bottom = BOREHOLES[name]
            top = np.interp(place, x, ground)
            ends = [top + 25, bottom]
            ax.plot([place, place], ends, color="white", lw=6)
            ax.plot([place, place], ends, color=INK, lw=2)
            for start, end in parts:
                (copper,) = ax.plot(
                    [place, place],
                    [top - start, top - end],
                    color=GREEN,
                    lw=6,
                    solid_capstyle="butt",
                )
        ax.legend(
            [copper],
            ["Copper in the boreholes"],
            loc="lower left",
            fontsize=11,
        )

    save_states(figure, "baohuashan", check, both=False)

    figure, ax = small_axes()
    ax.contourf(
        np.broadcast_to(x, grid["times"].shape),
        grid["elevation"],
        grid["times"],
        levels=np.arange(0, 3.01, 0.25),
        cmap="jet",
        extend="max",
    )
    ax.plot(x, ground, color=INK, lw=1.5)
    ax.set(xlim=(500, 1900), ylim=(-690, 215))

    def check_small():
        for name, parts in COPPER.items():
            place, bottom = BOREHOLES[name]
            top = np.interp(place, x, ground)
            ends = [top + 30, bottom]
            ax.plot([place, place], ends, color="white", lw=6)
            ax.plot([place, place], ends, color=INK, lw=2)
            for start, end in parts:
                ax.plot(
                    [place, place],
                    [top - start, top - end],
                    color=GREEN,
                    lw=6,
                    solid_capstyle="butt",
                )

    save_small(figure, "baohuashan", check_small)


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
    level = np.interp([x, POINT], ert.mesh_.x, ert.mesh_.elevation)
    ax.annotate(
        "Point proposed\nby the study",
        (POINT, level[1]),
        (POINT, level[1] + 17),
        fontsize=12,
        fontweight="bold",
        color=BLUE,
        ha="center",
        annotation_clip=False,
        arrowprops={"arrowstyle": "-|>", "color": BLUE, "lw": 2.5},
        zorder=9,
    )

    def check():
        ax.plot(
            *(x, level[0] - depth),
            marker="X",
            markersize=13,
            color="#ffb000",
            markeredgecolor=INK,
            zorder=9,
        )
        ax.annotate(
            "Torn membrane,\nfound by digging",
            (x, level[0] - depth),
            (52, 108),
            fontsize=12,
            fontweight="bold",
            ha="center",
            arrowprops={"arrowstyle": "-", "color": INK, "shrinkB": 7},
            zorder=8,
        )

    save_states(figure, "chaling", check, both=False)

    figure, ax = small_axes()
    madf.plot(ax=ax)
    for other in figure.axes[1:]:
        other.remove()
    ax.set_position((0, 0, 1, 1))
    ax.set_axis_off()
    ax.set_title("")
    # Without the words, nor the points of the detectors.
    points = [
        c for c in ax.collections if isinstance(c, PathCollection)
    ]
    dots = [line for line in ax.lines if line.get_marker() == "o"]
    for part in [*ax.texts, *points, *dots]:
        part.remove()
    ax.set(xlim=(95, 215), ylim=(98, 165))
    ax.plot(POINT, level[1] + 4, marker="v", ms=11, color=BLUE)

    def check_small():
        ax.plot(
            *(x, level[0] - depth),
            marker="X",
            markersize=15,
            color="#ffb000",
            markeredgecolor=INK,
            zorder=9,
        )

    save_small(figure, "chaling", check_small)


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
            with plt.rc_context({"font.size": 10}):
                draw_leak(folder)
    draw_code()


if __name__ == "__main__":
    main()
