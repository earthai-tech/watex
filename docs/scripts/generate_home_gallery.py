"""Draw the animated gallery of the home page.

Each plot is computed by WATex, takes its colors and its moves from
``watex-home.css``, and is complete without its animation.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from generate_example_leak_of_a_dam import simulate_dam
from generate_example_salt_near_a_borehole import simulate_years
from generate_example_volume_of_water import (
    pump_volumes,
    simulate_valley,
)
from generate_home_figures import (
    OUTPUT,
    path_of,
    scale,
    text_at,
    wait,
)
from generate_tutorial_ore import EAST, drill
from generate_tutorial_ore import clean as clean_ore
from generate_tutorial_ore import read as read_ore
from generate_user_guide_processing_lines import STEPS
from generate_user_guide_processing_lines import (
    simulate_line as simulate_bad_line,
)
from generate_user_guide_rivers import read_mara
from generate_user_guide_sip import simulate_line
from generate_user_guide_uncertainty import find_intervals

import watex as wx
from watex.plotting._style import SECTION

W, H = 480, 300
LEFT, RIGHT = 52, 464  # the sides of a plot


def write(name, label, parts):
    """Write one plot of the gallery."""
    body = "\n".join(parts)
    text = f"""\
<svg class="wx-scene-svg wx-plot" viewBox="0 0 {W} {H}"
 role="img" aria-label="{label}">
{body}
</svg>
"""
    file = OUTPUT / f"gallery-{name}.svg"
    file.write_text(text, encoding="utf-8")


def rows(to_y, values, unit=""):
    """Return the horizontal lines of a plot, with their values."""
    return [
        f'<path class="wx-grid" d="M{LEFT} {to_y(v):.0f} H{RIGHT}"/>'
        + text_at(LEFT - 8, to_y(v) + 5, f"{v:g}{unit}", "", "end")
        for v in values
    ]


def draw_sounding():
    data = wx.datasets.load_boundiali(sounding="SE4")
    ves = wx.VerticalSounding(n_layers=3).fit(data)
    points, layers = ves.data_, ves.layers_
    order = points["ab2"].argsort(kind="stable")
    to_x = scale(0, 115, LEFT, RIGHT)
    to_y = scale(20, 1500, 262, 40, log=True)
    top = np.r_[0, ves.depth_]
    foot = np.r_[ves.depth_, 115]
    steps_x = to_x(np.column_stack([top, foot]).ravel())
    steps_y = to_y(np.repeat(ves.resistivity_, 2))
    middle = layers.iloc[1]
    first = layers["thickness"].iloc[0]
    low = to_x(first + middle["thickness_low"])
    high = to_x(first + middle["thickness_high"])
    x, y = to_x(points["ab2"]), to_y(points["resistivity"])
    curve = np.asarray(ves.predicted_)[order]
    rock = ves.depth_[-1]
    write(
        "sounding",
        f"A sounding with three layers. The rock is at {rock:.0f} m.",
        [
            text_at(LEFT, 22, "Resistivity (ohm.m)", "", "start"),
            *rows(to_y, (30, 100, 300, 1000)),
            *(
                text_at(to_x(v), 288, f"{v} m")
                for v in (0, 25, 50, 75, 100)
            ),
            f'<rect class="wx-band-found" x="{low:.0f}" y="40" '
            f'width="{high - low:.0f}" height="222" {wait(3.6)}/>',
            f'<path class="wx-line wx-trace" pathLength="1" d="'
            f'{path_of(x.iloc[order], to_y(curve))}" {wait(1)}/>',
            f'<path class="wx-bad wx-trace" pathLength="1" d="'
            f'{path_of(steps_x, steps_y)}" {wait(2.2)}/>',
            *(
                f'<circle class="wx-dot wx-pop" cx="{a:.0f}" '
                f'cy="{b:.0f}" r="4" {wait(0.05 * i)}/>'
                for i, (a, b) in enumerate(zip(x, y, strict=True))
            ),
            text_at(
                high + 12,
                to_y(ves.resistivity_[-1]) + 32,
                f"Rock at {rock:.0f} m",
                "wx-big wx-late",
                "start",
                4,
            ),
        ],
    )


def draw_salt():
    lapse = wx.TimeLapse().fit(simulate_years())
    changes = lapse.changes_
    deep = changes["depth"].between(9, 18)
    names = ["2024", "2025", "2026"]
    along = changes[deep].groupby("x")[names].median()
    front = [along.index[along[y] < -50].max() for y in names]
    speed, start = np.polyfit([int(y) for y in names], front, 1)
    arrival = (150 - start) / speed
    to_x = scale(0, 195, 16, RIGHT)
    to_y = scale(0, 30, 72, 232)
    frames = []
    for i, name in enumerate(names):
        grid = changes.pivot(index="depth", columns="x", values=name)
        figure = plt.figure(figsize=(8, 8 * 160 / (RIGHT - 16)))
        ax = figure.add_axes((0, 0, 1, 1))
        ax.contourf(
            grid.columns,
            grid.index,
            grid,
            levels=[-100, -75, -60, -45, -30, -20],
            colors=[
                "#c2410c",
                "#e8660c",
                "#f7931e",
                "#fbb45c",
                "#fdd9a8",
            ],
        )
        ax.set(xlim=(0, 195), ylim=(30, 0))
        ax.set_axis_off()
        save_picture(figure, f"salt-{i}")
        kind = "wx-frame-last" if i == 2 else "wx-frame"
        frames.append(
            f'<g class="{kind}" {wait(0.3 + 1.1 * i)}>'
            f"{picture(f'salt-{i}', 16, 72, RIGHT - 16, 160)}"
            + text_at(
                16,
                24,
                f"Resistivity lost since 2023: {name}",
                "",
                "start",
            )
            + "</g>"
        )
    well, last = to_x(150), to_x(front[-1])
    middle = to_y(14)
    write(
        "salt",
        "Salt water that moves to a borehole. It arrives in "
        f"{int(arrival)}.",
        [
            f'<rect class="wx-ground" x="16" y="72" '
            f'width="{RIGHT - 16}" height="160"/>',
            *frames,
            f'<path class="wx-soil" d="M16 72 H{RIGHT}"/>',
            f'<path class="wx-pipe" d="M{well:.0f} 50 V200"/>'
            f'<path class="wx-pipe-in" d="M{well:.0f} 50 V200"/>',
            f'<path class="wx-limit wx-late" d="M{last + 8:.0f} '
            f'{middle:.0f} H{well - 12:.0f}" {wait(3.4)}/>',
            *(text_at(to_x(v), 254, f"{v} m") for v in (50, 100, 150)),
            text_at(
                RIGHT,
                286,
                f"At the borehole in {int(arrival)}",
                "wx-big wx-late",
                "end",
                3.8,
            ),
        ],
    )


def save_picture(figure, name):
    figure.savefig(
        OUTPUT / f"gallery-{name}.webp",
        dpi=110,
        transparent=True,
        pil_kwargs={"quality": 86},
    )
    plt.close(figure)


def picture(name, x, y, width, height):
    return (
        f'<image href="_static/home/gallery-{name}.webp" x="{x:.0f}" '
        f'y="{y:.0f}" width="{width:.0f}" height="{height:.0f}" '
        'preserveAspectRatio="none"/>'
    )


def save_section(model, kind, name, size, x, y, **options):
    """Save a section alone, to lay the drawing over it."""
    figure = plt.figure(figsize=(8, 8 * size[1] / size[0]))
    ax = figure.add_axes((0, 0, 1, 1))
    model.plot(kind, ax, title="", **options)
    for child in (*ax.texts, *ax.child_axes, *ax.lines):
        child.remove()
    ax.set(xlim=x, ylim=y)
    ax.set_axis_off()
    save_picture(figure, name)


def draw_frequencies():
    sip = wx.SIP().fit(simulate_line())
    size = (RIGHT - 16, 116)
    levels = [5, 10, 15, 20, 30, 40, 50, 60]
    shown = (0.05, 0.5, 5, 100)
    to_x = scale(0.03, 170, LEFT, RIGHT, log=True)
    to_y = scale(0, 85, 262, 172)
    frames = []
    for i, frequency in enumerate(shown):
        save_section(
            sip,
            "phase",
            f"frequency-{i}",
            size,
            (0, 115),
            (-16, 0),
            frequency=frequency,
            levels=levels,
        )
        kind = "wx-frame-last" if i == 3 else "wx-frame"
        a = to_x(frequency)
        frames.append(
            f'<g class="{kind}" {wait(0.3 + 1.1 * i)}>'
            f"{picture(f'frequency-{i}', 16, 34, *size)}"
            + text_at(
                16, 22, f"Phase at {frequency:g} Hz", "wx-big", "start"
            )
            + f'<path class="wx-now" d="M{a:.0f} 166 V262"/></g>'
        )
    lines = []
    for x, kind, delay in ((35, "wx-bad", 0), (80, "wx-line", 0.4)):
        seen = sip.spectrum(x=x, depth=7)
        path = path_of(to_x(seen["frequency"]), to_y(-seen["phase"]))
        lines.append(
            f'<path class="{kind} wx-trace" pathLength="1" '
            f'd="{path}" {wait(delay)}/>'
        )
    write(
        "frequencies",
        "Two polarized zones. One answers at low frequencies, the "
        "other at high frequencies.",
        [
            *rows(to_y, (0, 40, 80)),
            *frames,
            *lines,
            *(
                text_at(to_x(v), 288, f"{v:g} Hz")
                for v in (0.1, 1, 10, 100)
            ),
        ],
    )


def draw_leak():
    profile, ert, best = simulate_dam()
    x_shown = (0, 117)
    size = (RIGHT - LEFT, 112)
    save_section(ert, "section", "leak", size, x_shown, (-14, 0))
    to_x = scale(*x_shown, LEFT, RIGHT)
    to_y = scale(5, -45, 36, 142)
    x, y = to_x(profile["station"]), to_y(profile["potential"])
    at = to_x(best)
    write(
        "leak",
        f"The voltage at the surface of a dam. Water leaves at "
        f"{best:.0f} m.",
        [
            text_at(LEFT, 20, "Natural voltage (mV)", "", "start"),
            *rows(to_y, (0, -20, -40)),
            picture("leak", LEFT, 160, *size),
            f'<path class="wx-soil" d="M{LEFT} 160 H{RIGHT}"/>',
            f'<path class="wx-line wx-trace" pathLength="1" '
            f'd="{path_of(x, y)}"/>',
            f'<g class="wx-drop" {wait(2.2)}><path class="wx-now" '
            f'd="M{at:.0f} 36 V214"/>'
            f'<circle class="wx-best" cx="{at:.0f}" cy="214" r="8"/>'
            "</g>",
            text_at(
                at + 12,
                56,
                f"Leak at {best:.0f} m",
                "wx-big wx-late",
                "start",
                2.8,
            ),
            *(
                text_at(to_x(v), 292, f"{v} m")
                for v in (0, 25, 50, 75, 100)
            ),
        ],
    )


def draw_waters():
    """Take the Piper diagram of WATex, and put it in motion."""
    lab = pd.DataFrame(
        {
            "site": ["F1", "F2", "F3", "F4"],
            "Ca": [48, 60, 9, 75],
            "Mg": [12, 18, 4, 20],
            "Na": [14, 45, 110, 30],
            "K": [2, 6, 3, 4],
            "HCO3": [214, 150, 300, 210],
            "Cl": [12, 85, 15, 25],
            "SO4": [8, 25, 12, 20],
            "NO3": [4, 92, 2, 10],
        }
    )
    figure, ax = plt.subplots()
    wx.WaterQuality().fit(lab).plot(ax=ax)
    frame = [n for n in ax.lines if n.get_linestyle() != "None"]
    sites = [n for n in ax.lines if n.get_linestyle() == "None"]
    ends = np.concatenate([n.get_xydata() for n in frame])
    (x0, y0), (x1, y1) = ends.min(axis=0), ends.max(axis=0)
    zoom = 270 / (y1 - y0)

    def place(points):
        points = np.asarray(points, dtype=float)
        x = 240 + zoom * (points[:, 0] - (x0 + x1) / 2)
        return x, 288 - zoom * (points[:, 1] - y0)

    sides = [path_of(*place(n.get_xydata())) for n in frame]
    parts = [f'<path class="wx-grid" d="{side}"/>' for side in sides]
    kinds = ("wx-site-1", "wx-site-2", "wx-site-3", "wx-site-4")
    for i, (site, kind) in enumerate(zip(sites, kinds, strict=True)):
        x, y = place(site.get_xydata())
        start = 0.3 + 1.1 * i
        for a, b in ((0, 2), (1, 2)):
            parts.append(
                f'<path class="{kind} wx-trace wx-join" '
                'pathLength="1" '
                f'd="{path_of(x[[a, b]], y[[a, b]])}" '
                f"{wait(start + 0.2)}/>"
            )
        parts += [
            f'<circle class="{kind} wx-pop" cx="{a:.0f}" '
            f'cy="{b:.0f}" r="{r}" {wait(start + late)}/>'
            for a, b, r, late in zip(
                x, y, (6, 6, 8), (0, 0, 0.8), strict=True
            )
        ]
        parts.append(
            f'<circle class="{kind}" cx="26" cy="{26 + 24 * i}" '
            'r="6"/>'
            + text_at(40, 32 + 24 * i, site.get_label(), "", "start")
        )
    plt.close(figure)
    write("waters", "A Piper diagram of four waters.", parts)


def draw_predictions():
    flow, found, chosen = find_intervals()
    chosen = chosen[::2]
    to_x = scale(0, len(chosen) - 1, LEFT + 12, RIGHT - 8)
    to_y = scale(0, 20, 270, 40)
    parts = [
        text_at(LEFT, 22, "Flow (m3/h)", "", "start"),
        *rows(to_y, (0, 5, 10, 15)),
    ]
    inside = 0
    for i, row in enumerate(chosen):
        _, low, high = found[row]
        good = low <= flow[row] <= high
        inside += good
        x = to_x(i)
        parts.append(
            f'<rect class="wx-range wx-rise" x="{x - 6:.0f}" '
            f'y="{to_y(high):.0f}" width="12" rx="6" '
            f'height="{to_y(low) - to_y(high):.0f}" '
            f"{wait(0.05 * i)}/>"
            f'<circle class="{"wx-known-flow" if good else "wx-best"} '
            f'wx-drop" cx="{x:.0f}" cy="{to_y(flow[row]):.0f}" '
            f'r="5" {wait(1.6 + 0.08 * i)}/>'
        )
    parts.append(
        text_at(
            LEFT + 8,
            66,
            f"{inside} of {len(chosen)} inside",
            "wx-big wx-late",
            "start",
            3.8,
        )
    )
    write(
        "predictions",
        f"Predicted flows of {len(chosen)} boreholes with their "
        f"intervals. {inside} real flows are inside.",
        parts,
    )


def rank_sites():
    """Rank fifty boreholes of Bagoue that the model never saw."""
    known = wx.datasets.load_bagoue()
    known = known[known["flow"] > 0]
    learn = known.sample(320, random_state=0)
    hidden = known.drop(learn.index)
    study = wx.GroundwaterExploration(
        features=["power", "magnitude", "shape", "type", "geology"],
        minimum_flow=1.0,
        random_state=0,
    ).fit(learn)
    sites = study.predict(hidden.drop(columns="flow"))
    places = hidden.set_index("borehole")[["easting", "northing"]]
    return learn, sites[["flow", "low", "high"]].join(places)


def draw_map():
    learn, sites = rank_sites()
    # One kilometre has the same length in both directions.
    to_x = scale(725e3, 812e3, 16, 158)
    to_y = scale(1015e3, 1184e3, 290, 14)
    parts = [
        f'<circle class="wx-known" cx="{to_x(a):.0f}" '
        f'cy="{to_y(b):.0f}" r="2"/>'
        for a, b in learn[["easting", "northing"]].to_numpy()
    ]
    for rank in range(len(sites) - 1, -1, -1):
        site = sites.iloc[rank]
        best = "wx-best" if rank < 5 else "wx-new"
        parts.append(
            f'<circle class="{best} wx-pop" '
            f'cx="{to_x(site["easting"]):.0f}" '
            f'cy="{to_y(site["northing"]):.0f}" '
            f'r="{3 + 0.4 * site["flow"]:.1f}" '
            f"{wait(0.4 + 0.03 * (len(sites) - rank))}/>"
        )
    to_flow = scale(0, 15, 220, 460)
    parts.append(text_at(196, 24, "Best sites (m3/h)", "", "start"))
    for value in (0, 5, 10, 15):
        a = to_flow(value)
        parts.append(
            f'<path class="wx-grid" d="M{a:.0f} 40 V262"/>'
            + text_at(a, 286, f"{value}")
        )
    for i in range(5):
        site = sites.iloc[i]
        low, flow, high = to_flow(site[["low", "flow", "high"]])
        y = 62 + 44 * i
        delay = wait(2 + 0.25 * i)
        parts.append(
            text_at(196, y + 7, f"{i + 1}", "wx-big", "start")
            + f'<rect class="wx-range wx-grow" x="{low:.0f}" '
            f'y="{y - 9}" width="{high - low:.0f}" height="18" '
            f'rx="9" {delay}/>'
            f'<circle class="wx-best wx-pop" cx="{flow:.0f}" '
            f'cy="{y}" r="6" {delay}/>'
        )
    write(
        "map",
        "A map of boreholes, and the five best new sites with the "
        "intervals of their flows.",
        parts,
    )


def draw_survey():
    """A line measured in a simulated ground, before the field."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=20, spacing=5)
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(800)
    rho[mesh.box(depth=(0, 4))] = 200
    rho[mesh.box(x=(40, 55), depth=(4, 40))] = 60
    line = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)
    place = line.pseudo_position()
    seen = line.data["resistivity"].to_numpy()
    levels = np.geomspace(seen.min(), seen.max(), len(SECTION) + 1)
    colors = np.searchsorted(levels[1:-1], seen)
    order = np.lexsort((place["x"], place["depth"].round(3)))
    to_x = scale(0, 95, 24, 456)
    to_y = scale(0, place["depth"].max(), 78, 238)
    ground = [to_x(40), to_x(55)]
    parts = [
        text_at(
            16, 24, f"{len(seen)} measurements", "wx-big", "start"
        ),
        '<rect class="wx-ground" x="16" y="54" width="448" '
        'height="200"/>'
        f'<rect class="wx-band-found wx-stay" x="{ground[0]:.0f}" '
        f'y="66" width="{ground[1] - ground[0]:.0f}" height="188"/>'
        '<path class="wx-soil" d="M16 54 H464"/>',
        *(
            f'<path class="wx-soil" d="M{to_x(x):.0f} 46 v8"/>'
            for x in line.electrodes["x"]
        ),
        *(
            f'<circle class="wx-pop" cx="'
            f'{to_x(place["x"].iloc[row]):.0f}" cy="'
            f'{to_y(place["depth"].iloc[row]):.0f}" r="6" '
            f'fill="{SECTION[colors[row]]}" {wait(0.025 * i)}/>'
            for i, row in enumerate(order)
        ),
        *(text_at(to_x(v), 284, f"{v} m") for v in (0, 25, 50, 75)),
    ]
    write(
        "survey",
        "The measurements of a line, simulated over a fractured zone.",
        parts,
    )


def draw_reserve():
    """Fill the wet sand of the valley, and give its volume."""
    ert, section, hills = simulate_valley()
    size = (RIGHT - 16, 188)
    heights = (-27, 13)
    save_section(ert, "section", "reserve", size, (0, 195), heights)
    low, high = (
        pump_volumes(section, [limit], part)[0].round(-3)
        for limit, part in ((300, 0.10), (600, 0.25))
    )
    wet = section[
        (section["resistivity"] < 500) & (section["depth"] > 4)
    ]
    to_x = scale(0, 195, 16, RIGHT)
    to_y = scale(*heights, 224, 36)
    columns = wet.groupby("x")["depth"].agg(["min", "max"])
    surface = path_of(to_x(hills["x"]), to_y(hills["elevation"]))
    body = [
        f'<path class="wx-ground" d="{surface} V224 H16 Z"/>',
        picture("reserve", 16, 36, *size),
        f'<path class="wx-soil" d="{surface}"/>',
    ]
    for i, (x, (top, foot)) in enumerate(columns.iterrows()):
        a, b = to_x(x - 1.25), to_x(x + 1.25)
        body.append(
            f'<rect class="wx-water wx-rise" x="{a:.1f}" '
            f'y="{to_y(-top):.0f}" width="{b - a + 0.4:.1f}" '
            f'height="{to_y(-foot) - to_y(-top):.0f}" '
            f"{wait(0.6 + 0.06 * i)}/>"
        )
    body += [
        text_at(240, 24, "Water that can be pumped"),
        *(text_at(to_x(v), 246, f"{v} m") for v in (50, 100, 150)),
        text_at(
            RIGHT,
            282,
            f"{low:,.0f} to {high:,.0f} m3",
            "wx-big wx-late",
            "end",
            3.6,
        ),
    ]
    write(
        "reserve",
        "The wet sand of a valley, and the water that it can give.",
        body,
    )


def draw_ore():
    """Several lines of IP, and the borehole for the body they find."""
    block = wx.IP3D().fit(clean_ore(read_ore())).block_
    bodies = wx.TargetBodies(
        resistivity=(150, None), chargeability=(25, None)
    ).fit(block)
    hole = bodies.plan_holes().loc[1]
    met = drill(hole)
    if (
        met is None
        or max(
            abs(met[0] - hole["enter"]), abs(met[1] - hole["leave"])
        )
        > 3
    ):
        raise RuntimeError("The text of the home page is not true")
    cells = block.to_frame()
    rows = cells["northing"].unique()
    row = rows[np.abs(rows - hole["northing"]).argmin()]
    cells = cells[cells["northing"] == row]
    cells = cells.assign(x=cells["easting"] - EAST)
    section = {
        name: cells.pivot(index="depth", columns="x", values=name)
        for name in ("chargeability", "elevation")
    }
    x = section["elevation"].columns.to_numpy()
    top = section["elevation"].iloc[0] + cells["depth"].min()
    west, east, low, high = 130, 490, 148, 282
    # One metre has the same length in both directions.
    to_x = scale(west, east, 16, RIGHT)
    zoom = (RIGHT - 16) / (east - west)
    to_y = scale(high, low, 62, 62 + zoom * (high - low))
    figure = plt.figure(figsize=(8, 8 * (high - low) / (east - west)))
    ax = figure.add_axes((0, 0, 1, 1))
    heights = section["elevation"].to_numpy()
    ax.contourf(
        np.broadcast_to(x, heights.shape),
        heights,
        section["chargeability"],
        levels=[15, 20, 25, 35, 45, 100],
        colors=["#fdd9a8", "#fbb45c", "#f7931e", "#e8660c", "#c2410c"],
    )
    ax.set(xlim=(west, east), ylim=(low, high))
    ax.set_axis_off()
    save_picture(figure, "ore")
    shown = (x >= west) & (x <= east)
    ground = path_of(to_x(x[shown]), to_y(top.to_numpy()[shown]))
    foot = to_y(low)
    side = np.cos(np.radians(hole["dip"])) * np.sin(
        np.radians(hole["azimuth"])
    )
    down = np.sin(np.radians(hole["dip"]))

    def along(*depths):
        at = np.array(depths, dtype=float)
        return (
            to_x(hole["easting"] - EAST + at * side),
            to_y(hole["elevation"] - at * down),
        )

    inside = along(hole["enter"], hole["leave"])
    write(
        "ore",
        "A section of the polarization, with a body of ore and the "
        "inclined borehole that crosses it.",
        [
            text_at(16, 24, "Chargeability", "", "start"),
            f'<path class="wx-ground" d="{ground} '
            f'V{foot:.0f} H16 Z"/>',
            f'<g class="wx-frame-last" {wait(0.3)}>'
            + picture("ore", 16, 62, RIGHT - 16, foot - 62)
            + "</g>",
            f'<path class="wx-soil" d="{ground}"/>',
            f'<path class="wx-pipe wx-trace" pathLength="1" d="'
            f'{path_of(*along(0, hole["length"]))}" {wait(1.2)}/>',
            f'<path class="wx-line wx-trace" pathLength="1" d="'
            f'{path_of(*inside)}" {wait(2.6)}/>',
            *(
                f'<circle class="wx-dot wx-pop" cx="{a:.0f}" '
                f'cy="{b:.0f}" r="6" {wait(3 + i)}/>'
                for i, (a, b) in enumerate(zip(*inside, strict=True))
            ),
            *(
                text_at(to_x(v), foot + 24, f"{v} m")
                for v in (200, 300, 400)
            ),
            text_at(
                RIGHT,
                24,
                f"Ore from {hole['enter']:.0f} to "
                f"{hole['leave']:.0f} m",
                "wx-big wx-late",
                "end",
                4.2,
            ),
        ],
    )


def draw_river():
    """The flow of ten weeks, and the matter that it carried."""
    _, river, _ = read_mara()
    inside = river["date"].between("2014-10-06", "2014-12-15")
    flux = wx.SedimentFlux().fit(river[inside])
    series = flux.series_.set_index("date")
    series = series[["flow", "total"]].resample("6h").mean().dropna()
    first = series.index[0]
    day = (series.index - first).total_seconds() / 86400
    length = day.max()
    half = flux.half_time_ / 100 * length
    to_x = scale(0, length, LEFT, RIGHT)
    to_flow = scale(0, 100, 142, 40)
    to_total = scale(0, 45, 262, 172)
    total = series["total"] / 1000
    filled = path_of(to_x(day), to_total(total))
    months = [
        (np.datetime64(f"2014-{m}-01") - first.to_datetime64())
        / np.timedelta64(1, "D")
        for m in (11, 12)
    ]
    write(
        "river",
        "The flow of the Mara River during ten weeks, and the "
        f"{flux.total_:,.0f} tonnes of soil that it carried.",
        [
            text_at(LEFT, 22, "Flow (m3/s)", "", "start"),
            *rows(to_flow, (0, 50, 100)),
            text_at(LEFT, 166, "Soil carried (1000 t)", "", "start"),
            *rows(to_total, (0, 20, 40)),
            f'<path class="wx-area" d="{filled} '
            f'V{to_total(0):.0f} H{LEFT} Z"/>',
            f'<path class="wx-line wx-thin wx-trace" pathLength="1" '
            f'd="{path_of(to_x(day), to_flow(series["flow"]))}"/>',
            f'<path class="wx-bad wx-trace" pathLength="1" '
            f'd="{filled}" {wait(0.4)}/>',
            *(
                text_at(to_x(at), 288, name)
                for at, name in zip(
                    months, ("November", "December"), strict=True
                )
            ),
            text_at(
                RIGHT,
                22,
                f"Half of it in {half:.0f} days",
                "wx-big wx-late",
                "end",
                2.8,
            ),
        ],
    )


def draw_cleaning():
    """A line with a bad electrode, before and after the steps."""
    field = simulate_bad_line()
    work = wx.DataProcessor(STEPS).fit(field)
    size, shown = (RIGHT - 16, 96), (0, 155)
    clay = (60, 95, 3, 14)
    to_x = scale(*shown, 16, RIGHT)
    to_y = scale(0, 16, 156, 252)
    frames = []
    for i, (title, data) in enumerate(
        (("All the values", field), ("After the steps", work.data_))
    ):
        ert = wx.ERT(robust=False).fit(data)
        save_section(
            ert,
            "section",
            f"cleaning-{i}",
            size,
            shown,
            (-16, 0),
            levels=[20, 30, 50, 80, 120, 160, 250, 350, 500],
        )
        kind = "wx-frame-last" if i else "wx-frame wx-long"
        frames.append(
            f'<g class="{kind}" {wait(2.6 if i else 0)}>'
            f"{picture(f'cleaning-{i}', 16, 156, *size)}"
            + text_at(16, 146, title, "wx-big", "start")
            + "</g>"
        )
    # The first half holds each measurement once, without its repeat.
    count = len(field) // 2
    survey = wx.ElectricalSurvey(field.iloc[:count])
    place = survey.pseudo_position()
    bad = (field[["a", "b", "m", "n"]].iloc[:count] == 45).any(axis=1)
    to_depth = scale(0, place["depth"].max(), 40, 118)
    dots = []
    order = place["x"].argsort(kind="stable")
    for rank, row in enumerate(order):
        kind = "wx-best" if bad.iloc[row] else "wx-new"
        late = 1.2 if bad.iloc[row] else 0
        dots.append(
            f'<circle class="{kind} wx-pop" '
            f'cx="{to_x(place["x"].iloc[row]):.0f}" '
            f'cy="{to_depth(place["depth"].iloc[row]):.0f}" '
            f'r="4" {wait(late + 0.003 * rank)}/>'
        )
    a, b, top, foot = clay
    write(
        "cleaning",
        "The measurements of a line, those of a bad electrode in "
        "orange, and the section before and after the correction.",
        [
            text_at(16, 22, "Bad electrode at 45 m", "", "start"),
            *dots,
            *frames,
            f'<path class="wx-true" d="M{to_x(a):.0f} '
            f"{to_y(top):.0f} H{to_x(b):.0f} V{to_y(foot):.0f} "
            f'H{to_x(a):.0f} Z"/>',
            f'<path class="wx-soil" d="M16 156 H{RIGHT}"/>',
            *(
                text_at(to_x(v), 276, f"{v} m")
                for v in (25, 50, 75, 100, 125)
            ),
        ],
    )


if __name__ == "__main__":
    draw_sounding()
    draw_salt()
    draw_frequencies()
    draw_leak()
    draw_waters()
    draw_predictions()
    draw_map()
    draw_survey()
    draw_reserve()
    draw_cleaning()
    draw_ore()
    draw_river()
