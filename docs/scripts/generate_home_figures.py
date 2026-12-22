"""Draw the pictures of the home page.

The curve at the top is the measured profile of Gbalo, line 3. The
station with the drill is the one that ``ResistivityProfiling``
finds. The ground under the curve is only a drawing.
"""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import watex as wx
from watex.exceptions import ConvergenceWarning
from watex.plotting._style import SECTION

OUTPUT = Path(__file__).parents[1] / "source" / "_static" / "home"
WIDTH, HEIGHT = 640, 470
SURFACE, WEATHERED, FRESH = 205, 268, 372


def path_of(x, y):
    """Return the SVG path of a line."""
    points = [f"{a:.1f} {b:.1f}" for a, b in zip(x, y, strict=True)]
    return "M" + " L".join(points)


def layer(x, top, shift, waves):
    """Return a layer that goes from ``top`` to the bottom."""
    y = top + waves * np.sin(x / 90 + shift)
    return f"{path_of(x, y)} L{WIDTH} {HEIGHT} L0 {HEIGHT} Z"


def make_ground():
    erp = wx.ResistivityProfiling().fit(wx.datasets.load_gbalo(line=3))
    profile = erp.data_
    station = profile["station"].to_numpy()
    rho = profile["resistivity"].to_numpy()

    def to_x(value):
        part = (value - station[0]) / (station[-1] - station[0])
        return 40 + part * (WIDTH - 80)

    x = to_x(station)
    y = 160 - (rho - rho.min()) / (rho.max() - rho.min()) * 100
    drill = to_x(erp.station_)
    left, right = to_x(erp.zone_["station"].iloc[[0, -1]].to_numpy())
    lowest = y.max()
    across = np.arange(0, WIDTH + 1, 8)
    electrodes = "".join(
        f'<path d="M{a:.0f} {SURFACE - 9} v16"/>' for a in x
    )
    text = 'font-family="system-ui, sans-serif" font-size="13"'
    return f"""\
<svg class="wx-ground" viewBox="0 0 {WIDTH} {HEIGHT}" role="img"
 aria-label="A measured resistivity profile. Its lowest value, at \
{erp.station_:.0f} metres, is where to drill.">
<rect width="{WIDTH}" height="{HEIGHT}" fill="#f6fbfe"/>
<rect x="{left:.0f}" y="34" width="{right - left:.0f}"
 height="{SURFACE - 34}" fill="#f7931e" opacity=".16"/>
<path d="{layer(across, SURFACE, 0, 0)}" fill="#e2b77c"/>
<path d="{layer(across, WEATHERED, 1, 7)}" fill="#b98a5c"/>
<path d="{layer(across, FRESH, 2, 9)}" fill="#6d6a70"/>
<path d="M{drill - 34:.0f} 262 L{drill + 26:.0f} 262 \
L{drill + 12:.0f} 360 L{drill + 34:.0f} {HEIGHT} \
L{drill - 14:.0f} {HEIGHT} L{drill - 24:.0f} 350 Z" fill="#1b9fd4"/>
<g fill="none" stroke="#d8f2fd" stroke-width="2.5"
 stroke-linecap="round" stroke-dasharray="8 20">
<path class="wx-flow" d="M{drill - 24:.0f} 455 V275"/>
<path class="wx-flow" d="M{drill + 22:.0f} 460 V280"/>
</g>
<path d="M{drill:.0f} {SURFACE - 46} V420" stroke="#0a3d56"
 stroke-width="7"/>
<path d="M{drill:.0f} {SURFACE - 46} V420" stroke="#ffffff"
 stroke-width="2"/>
<path d="M0 {SURFACE} H{WIDTH}" stroke="#5f7d3a" stroke-width="5"/>
<g stroke="#0a3d56" stroke-width="3">{electrodes}</g>
<path class="wx-curve" pathLength="1" d="{path_of(x, y)}" fill="none"
 stroke="#0b6f94" stroke-width="3.5" stroke-linejoin="round"/>
<circle cx="{drill:.0f}" cy="{lowest:.0f}" r="7" fill="#f7931e"
 stroke="#ffffff" stroke-width="2.5"/>
<g {text} fill="#10303f">
<text x="40" y="24">Resistivity measured at Gbalo, line 3</text>
<text x="{right + 12:.0f}" y="{lowest + 5:.0f}" font-weight="700">\
{erp.resistivity_:.0f} ohm.m at {erp.station_:.0f} m: drill here</text>
<text x="40" y="243">Weathered layer</text>
<text x="40" y="330" fill="#ffffff">Fissured rock</text>
<text x="40" y="440" fill="#ffffff">Fresh rock</text>
<text x="{drill + 48:.0f}" y="440" fill="#ffffff">Fracture zone \
with water</text>
</g>
</svg>
"""


# --- The five steps from the field to the borehole -------------------
# The drawings take their colors from watex-home.css, and move only
# through its animations. Each scene is complete without them.

W, H = 760, 440


def scene(name, label, body):
    """Write one drawing."""
    text = f"""\
<svg class="wx-scene-svg" viewBox="0 0 {W} {H}" role="img"
 aria-label="{label}">
{body}
</svg>
"""
    file = OUTPUT / f"story-{name}.svg"
    file.write_text(text, encoding="utf-8")


def wait(seconds):
    """Return the style that starts a move later."""
    return f'style="animation-delay:{seconds:.2f}s"'


def scale(low, high, start, end, log=False):
    """Return a function from values to positions."""

    def place(value):
        ends = np.array([low, high], dtype=float)
        if log:
            value, ends = np.log10(value), np.log10(ends)
        part = (value - ends[0]) / (ends[1] - ends[0])
        return start + part * (end - start)

    return place


def draw_profile():
    erp = wx.ResistivityProfiling().fit(wx.datasets.load_gbalo(line=3))
    profile = erp.data_
    to_x = scale(300, 440, 78, 730)
    to_y = scale(400, 1800, 360, 50)
    x, y = to_x(profile["station"]), to_y(profile["resistivity"])
    left, right = to_x(erp.zone_["station"].iloc[[0, -1]].to_numpy())
    low, high = to_x(erp.station_), to_y(erp.resistivity_)
    parts = []
    for value in (500, 1000, 1500):
        parts.append(
            f'<path class="wx-grid" d="M78 {to_y(value):.0f} H730"/>'
            f'<text x="66" y="{to_y(value) + 5:.0f}" '
            f'text-anchor="end">{value}</text>'
        )
    parts += [
        f'<text x="{to_x(v):.0f}" y="388" text-anchor="middle">'
        f"{v} m</text>"
        for v in (300, 340, 380, 420)
    ]
    parts.append(
        f'<rect class="wx-band-found" x="{left:.0f}" y="40" '
        f'width="{right - left:.0f}" height="320" {wait(2.4)}/>'
        f'<path class="wx-area" d="{path_of(x, y)} L{x.iloc[-1]:.0f} '
        f'360 L{x.iloc[0]:.0f} 360 Z"/>'
        f'<path class="wx-line wx-trace" pathLength="1" '
        f'd="{path_of(x, y)}"/>'
    )
    parts += [
        f'<circle class="wx-dot wx-pop" cx="{a:.0f}" cy="{b:.0f}" '
        f'r="5" {wait(0.15 * i)}/>'
        for i, (a, b) in enumerate(zip(x, y, strict=True))
    ]
    parts.append(
        f'<g class="wx-drop" {wait(2.8)}>'
        f'<path class="wx-mark" d="M{low:.0f} {high - 14:.0f} '
        f'l-13 -22 h26 Z"/></g>'
        f'<g class="wx-late" {wait(3.3)}><text class="wx-big" '
        f'x="{right + 14:.0f}" y="{high - 28:.0f}">Drill at '
        f"{erp.station_:.0f} m</text>"
        f'<text class="wx-minor" x="{right + 14:.0f}" '
        f'y="{high - 6:.0f}">'
        f"{erp.resistivity_:.0f} ohm.m, the lowest</text></g>"
        '<text x="78" y="26">Apparent resistivity (ohm.m)</text>'
        '<path class="wx-axis" d="M78 360 H730"/>'
    )
    scene(
        "profile",
        "A resistivity profile. The lowest value is at 360 metres.",
        "\n".join(parts),
    )


def simulate_hill():
    """The ground of the example "Is it water or clay?"."""
    x = np.linspace(0, 235, 60)
    hill = 8 * np.exp(-(((x - 70) / 55) ** 2))
    valley = 3 * np.exp(-(((x - 190) / 40) ** 2))
    surface = pd.DataFrame({"x": x, "elevation": hill - valley})
    flat = wx.make_survey("dipole_dipole", n_electrodes=48, spacing=5)
    plan = wx.ElectricalSurvey(flat.to_frame(), topography=surface)
    mesh = wx.Mesh2D.from_survey(plan)
    rho, m = mesh.fill(700), mesh.fill(4)
    rho[mesh.box(depth=(0, 5))] = 180
    rho[mesh.box(x=(62, 76), depth=(5, 45))] = 45
    clay = mesh.box(x=(155, 185), depth=(4, 15))
    rho[clay], m[clay] = 40, 70
    ground = wx.Ground2D(mesh, rho, chargeability=m)
    return surface, ground.simulate(plan, noise=0.02, random_state=0)


LINE = (-5, 240)  # what the pictures show, in metres
HEIGHT_SHOWN = (-31, 11)


def save_section(model, kind, name, levels):
    """Save a section without any text, to lay the drawing over."""
    figure = plt.figure(figsize=(9.5, 4.2))
    ax = figure.add_axes((0, 0, 1, 1))
    model.plot(kind, ax, levels=levels, title="")
    for child in (*ax.texts, *ax.child_axes, *ax.lines):
        child.remove()
    ax.set(xlim=LINE, ylim=HEIGHT_SHOWN)
    ax.set_axis_off()
    figure.savefig(
        OUTPUT / f"story-{name}.webp",
        dpi=160,
        transparent=True,
        pil_kwargs={"quality": 88},
    )
    plt.close(figure)


def draw_sections():
    surface, line = simulate_hill()
    levels = np.geomspace(45, 850, 16)
    steps = (1, 2, 3, 4)
    models = []
    with warnings.catch_warnings():
        # The first iterations are stopped on purpose.
        warnings.simplefilter("ignore", ConvergenceWarning)
        for n in steps:
            models.append(wx.ERT(max_iter=n).fit(line))
    ip = wx.IP().fit(line)
    models.append(ip)
    for i, model in enumerate(models):
        save_section(model, "section", f"section-{i}", levels)
    save_section(ip, "ip", "polarization", np.linspace(5, 65, 16))

    to_x = scale(*LINE, 0, W)
    to_y = scale(*HEIGHT_SHOWN, 390, 54)
    x = to_x(surface["x"].to_numpy())
    y = to_y(surface["elevation"].to_numpy())
    electrodes = " ".join(
        f"M{to_x(e):.1f} "
        f"{to_y(np.interp(e, *surface.to_numpy().T)) - 8:.1f} v8"
        for e in line.electrodes["x"]
    )
    hill = (
        f'<path class="wx-soil" d="{path_of(x, y)}"/>'
        f'<path class="wx-soil" d="{electrodes}"/>'
    )

    def picture(name, extra=""):
        return (
            f'<image href="_static/home/story-{name}.webp" x="0" '
            f'y="54" width="{W}" height="336" {extra}/>'
        )

    def place(at, depth):
        height = np.interp(at, *surface.to_numpy().T) - depth
        return to_x(at), to_y(height)

    frames, words = [], []
    for i, model in enumerate(models):
        last = i == len(models) - 1
        kind = "wx-frame-last" if last else "wx-frame"
        delay = wait(0.5 + 0.8 * i)
        frames.append(
            picture(f"section-{i}", f'class="{kind}" {delay}')
        )
        words.append(
            f'<text class="{kind}" x="20" y="30" {delay}>Iteration '
            f"{model.n_iter_}: the section misses the data by "
            f"{model.misfit_:.0f}%</text>"
        )
    left, right = place(69, 10), place(170, 9)
    rings = "".join(
        f'<circle class="wx-ring wx-late" cx="{a:.0f}" cy="{b:.0f}" '
        f'r="30" {wait(4.6 + 0.3 * i)}/>'
        f'<text class="wx-on wx-late" x="{a:.0f}" y="{b + 8:.0f}" '
        f'text-anchor="middle" {wait(4.6 + 0.3 * i)}>?</text>'
        for i, (a, b) in enumerate((left, right))
    )
    bar = color_bar(levels, "ohm.m")
    scene(
        "section",
        "A resistivity section with two conductive zones.",
        "\n".join([*frames, hill, *words, rings, bar]),
    )

    top = place(69, 0)
    foot = place(69, 22)
    body = [
        picture(f"section-{len(models) - 1}"),
        f'<g class="wx-wipe">{picture("polarization")}</g>',
        '<path class="wx-scan" d="M0 44 V392"/>',
        hill,
        f'<g class="wx-drill" {wait(3.4)}>'
        f'<path class="wx-pipe" d="M{top[0]:.0f} {top[1] - 26:.0f} '
        f'V{foot[1]:.0f}"/>'
        f'<path class="wx-pipe-in" d="M{top[0]:.0f} '
        f'{top[1] - 26:.0f} V{foot[1]:.0f}"/></g>',
        f'<g class="wx-late" {wait(4)}><text class="wx-big" '
        f'x="{top[0] + 16:.0f}" y="{top[1] - 14:.0f}">'
        "Drill here</text>"
        f'<text class="wx-on" x="{right[0]:.0f}" '
        f'y="{right[1] + 7:.0f}" text-anchor="middle">Clay</text></g>',
        '<text x="20" y="30">Resistivity, then chargeability</text>',
        color_bar(np.linspace(5, 65, 16), "mV/V"),
    ]
    scene(
        "polarization",
        "The same ground. Only the right zone is polarized.",
        "\n".join(body),
    )


def color_bar(levels, unit):
    """Return the colors, with the values of the ends."""
    boxes = "".join(
        f'<rect x="{20 + 15 * i}" y="404" width="14" height="12" '
        f'fill="{color}"/>'
        for i, color in enumerate(SECTION)
    )
    end = 20 + 15 * len(SECTION) + 8
    return (
        f'<g class="wx-minor">{boxes}'
        f'<text x="{end}" y="416">{levels[0]:.0f} to '
        f"{levels[-1]:.0f} {unit}</text></g>"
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
    to_x = scale(725e3, 812e3, 20, 230)
    to_y = scale(1015e3, 1184e3, 428, 20)
    parts = [
        f'<circle class="wx-known" cx="{to_x(a):.0f}" '
        f'cy="{to_y(b):.0f}" r="3"/>'
        for a, b in learn[["easting", "northing"]].to_numpy()
    ]
    for rank in range(len(sites) - 1, -1, -1):
        site = sites.iloc[rank]
        best = "wx-best" if rank < 6 else "wx-new"
        parts.append(
            f'<circle class="{best} wx-pop" '
            f'cx="{to_x(site["easting"]):.0f}" '
            f'cy="{to_y(site["northing"]):.0f}" '
            f'r="{4 + 0.6 * site["flow"]:.1f}" '
            f"{wait(0.4 + 0.03 * (len(sites) - rank))}/>"
        )
    to_flow = scale(0, 15, 330, 730)
    parts.append(
        '<text x="286" y="40">Six best sites, flow in m3/h</text>'
    )
    for value in (0, 5, 10, 15):
        a = to_flow(value)
        parts.append(
            f'<path class="wx-grid" d="M{a:.0f} 62 V388"/>'
            f'<text x="{a:.0f}" y="412" text-anchor="middle">'
            f"{value}</text>"
        )
    for i in range(6):
        site = sites.iloc[i]
        low, flow, high = to_flow(site[["low", "flow", "high"]])
        y = 88 + 54 * i
        delay = wait(2 + 0.25 * i)
        parts.append(
            f'<text class="wx-big" x="286" y="{y + 7}">{i + 1}</text>'
            f'<rect class="wx-range wx-grow" x="{low:.0f}" '
            f'y="{y - 11}" width="{high - low:.0f}" height="22" '
            f'rx="11" {delay}/>'
            f'<circle class="wx-best wx-pop" cx="{flow:.0f}" '
            f'cy="{y}" r="7" {delay}/>'
        )
    scene(
        "map",
        "A map of boreholes, and the six best new sites with the "
        "intervals of their flows.",
        "\n".join(parts),
    )


def draw_pumping():
    field = pd.DataFrame(
        {
            "time": [1, 3, 10, 30, 100, 300, 1000, 2880],
            "drawdown": [3.1, 3.5, 3.9, 4.3, 4.7, 5.1, 5.5, 5.9],
        }
    )
    test = wx.PumpingTest().fit(field, pumping_rate=6)
    flow = test.long_term_yield(available_drawdown=7, years=10)
    years = np.geomspace(1 / 525600, 10, 60)
    # A small drawdown keeps the yields under the flow of the test.
    fall = 6 / np.array(
        [test.long_term_yield(1, years=t) for t in years]
    )
    to_x = scale(years[0], 10, 70, 725, log=True)
    to_y = scale(0, 9, 40, 385)
    x, limit = to_x(years), to_y(7)
    ticks = {
        "1 min": 1 / 525600,
        "1 h": 1 / 8766,
        "1 day": 1 / 365.25,
        "1 month": 1 / 12,
        "10 years": 10,
    }
    parts = [
        f'<text x="{to_x(v):.0f}" y="420" text-anchor="'
        f'{"end" if v == 10 else "middle"}">{name}</text>'
        for name, v in ticks.items()
    ]
    parts += [
        f'<path class="wx-grid" d="M70 {to_y(v):.0f} H725"/>'
        f'<text x="58" y="{to_y(v) + 5:.0f}" text-anchor="end">'
        f"{v} m</text>"
        for v in (0, 2, 4, 6)
    ]
    late = to_x(np.interp(7, fall, years))
    parts.append(
        f'<rect class="wx-dry" x="70" y="{limit:.0f}" width="655" '
        f'height="{385 - limit:.0f}"/>'
        f'<path class="wx-limit" d="M70 {limit:.0f} H725"/>'
        f'<text class="wx-minor" x="84" y="{limit + 26:.0f}">'
        "The pump runs dry</text>"
        f'<path class="wx-bad wx-trace" pathLength="1" '
        f'd="{path_of(x, to_y(fall))}" {wait(1.4)}/>'
        f'<path class="wx-line wx-trace" pathLength="1" '
        f'd="{path_of(x, to_y(fall * flow / 6))}" {wait(3)}/>'
        f'<circle class="wx-bad-end wx-pop" cx="{late:.0f}" '
        f'cy="{limit:.0f}" r="9" {wait(2.9)}/>'
        f'<text class="wx-late" x="{late - 14:.0f}" '
        f'y="{limit + 26:.0f}" text-anchor="end" {wait(3)}>'
        "6 m3/h: too much</text>"
        f'<text class="wx-big wx-late" x="722" y="196" '
        f'text-anchor="end" {wait(4.8)}>{flow:.1f} m3/h lasts '
        "ten years</text>"
    )
    parts += [
        f'<circle class="wx-dot wx-pop" cx="{a:.0f}" cy="{b:.0f}" '
        f'r="6" {wait(0.15 * i)}/>'
        for i, (a, b) in enumerate(
            zip(
                to_x(field["time"] / 525960),
                to_y(field["drawdown"]),
                strict=True,
            )
        )
    ]
    parts.append('<text x="70" y="24">Drawdown in the borehole</text>')
    scene(
        "pumping",
        "Drawdown for ten years. The flow of the test empties the "
        "borehole, a smaller one does not.",
        "\n".join(parts),
    )


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    file = OUTPUT / "ground.svg"
    file.write_text(make_ground(), encoding="utf-8")
    draw_profile()
    draw_sections()
    draw_map()
    draw_pumping()
