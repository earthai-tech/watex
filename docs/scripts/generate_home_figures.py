"""Draw the five steps of the home page.

``watex-hero.js`` draws the landscape at the top of the page.
"""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import watex as wx
from watex.exceptions import ConvergenceWarning
from watex.plotting._style import SECTION

SOURCE = Path(__file__).parents[1] / "source"
OUTPUT = SOURCE / "_static" / "home"
DATA = SOURCE / "app" / "data"


def path_of(x, y):
    """Return the SVG path of a line."""
    points = [f"{a:.1f} {b:.1f}" for a, b in zip(x, y, strict=True)]
    return "M" + " L".join(points)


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


# --- The village -----------------------------------------------------
# One ground for the first four steps: the simulated village of the
# page "A complete study". The distances have the same place in all of
# them, so that the eye follows 70 m and 160 m.

to_x = scale(0, 235, 46, 744)
to_y = scale(318, 262, 172, 404)  # elevation
to_rho = scale(0, 650, 150, 52)

CLAY, WATER = 70, 160  # the two places, in metres
REST, PUMP, FOOT = 10, 25, 45  # depths in the borehole, in metres


def read_village():
    """Return the profile, the line and the elevations."""
    hill = pd.read_csv(DATA / "village_topography.csv")
    line = pd.read_csv(DATA / "village_line.csv")
    profile = pd.read_csv(DATA / "village_profile.csv")
    return profile, wx.ElectricalSurvey(line, hill), hill


def text_at(x, y, words, kind="", anchor="middle", after=None):
    """Return a text of the drawing."""
    delay = "" if after is None else wait(after)
    return (
        f'<text class="{kind}" x="{x:.0f}" y="{y:.0f}" '
        f'text-anchor="{anchor}" {delay}>{words}</text>'
    )


def title(words):
    """Say what the drawing shows. The page gives the decision."""
    return text_at(46, 30, words, "wx-big", "start")


class Village:
    """The parts that the steps share."""

    def __init__(self):
        self.profile, self.line, self.hill = read_village()
        self.erp = wx.ResistivityProfiling().fit(self.profile)

    def place(self, x, depth=0):
        """Return the position of a point of the ground."""
        height = np.interp(x, self.hill["x"], self.hill["elevation"])
        return to_x(x), to_y(height - depth)

    def surface(self):
        x, y = to_x(self.hill["x"]), to_y(self.hill["elevation"])
        return f'<path class="wx-soil" d="{path_of(x, y)}"/>'

    def ground(self):
        """The ground before any image of it."""
        x, y = to_x(self.hill["x"]), to_y(self.hill["elevation"])
        return (
            f'<path class="wx-ground" d="{path_of(x, y)} '
            f'L{x.iloc[-1]:.0f} 404 L{x.iloc[0]:.0f} 404 Z"/>'
        )

    def axis(self):
        return "".join(
            text_at(to_x(v), 430, f"{v} m")
            for v in (0, 50, 100, 150, 200)
        )

    def curve(self, moving=False):
        """The profile over the ground, drawn or already there."""
        x = to_x(self.profile["station"])
        y = to_rho(self.profile["resistivity"])
        trace, pop = ("wx-trace", "wx-pop") if moving else ("", "")
        parts = [
            f'<path class="wx-grid" d="M46 {to_rho(v):.0f} H744"/>'
            + text_at(40, to_rho(v) + 5, f"{v}", "wx-minor", "end")
            for v in (0, 300, 600)
        ]
        parts.append(
            f'<path class="wx-line {trace}" pathLength="1" '
            f'd="{path_of(x, y)}"/>'
        )
        parts += [
            f'<circle class="wx-dot {pop}" cx="{a:.0f}" '
            f'cy="{b:.0f}" r="5" {wait(0.12 * i)}/>'
            for i, (a, b) in enumerate(zip(x, y, strict=True))
        ]
        return "".join(parts)

    def guide(self, x, after=None):
        """Join a station of the profile to the ground under it."""
        rho = np.interp(
            x, self.profile["station"], self.profile["resistivity"]
        )
        a, b = self.place(x)
        late = "" if after is None else "wx-late"
        return (
            f'<path class="wx-limit {late}" d="M{a:.0f} '
            f'{to_rho(rho) + 8:.0f} V{b:.0f}" {wait(after or 0)}/>'
        )


def save_section(model, kind, name, levels):
    """Save a section without any text, to lay the drawing over."""
    figure = plt.figure(figsize=(9.5, 9.5 * 232 / 698))
    ax = figure.add_axes((0, 0, 1, 1))
    model.plot(kind, ax, levels=levels, title="")
    for child in (*ax.texts, *ax.child_axes, *ax.lines):
        child.remove()
    ax.set(xlim=(0, 235), ylim=(262, 318))
    ax.set_axis_off()
    figure.savefig(
        OUTPUT / f"story-{name}.webp",
        dpi=160,
        transparent=True,
        pil_kwargs={"quality": 88},
    )
    plt.close(figure)


def picture(name, extra=""):
    return (
        f'<image href="_static/home/story-{name}.webp" x="46" y="172" '
        f'width="698" height="232" {extra}/>'
    )


def draw_profile(village):
    station = village.erp.station_
    x, y = village.place(station, 14)
    scene(
        "profile",
        "A resistivity profile over a hill. Its lowest value is at "
        f"{station:.0f} metres.",
        "\n".join(
            [
                title("Resistivity profile"),
                text_at(744, 30, "ohm.m", "", "end"),
                village.ground(),
                village.surface(),
                village.curve(moving=True),
                village.guide(station, 2.4),
                f'<circle class="wx-best wx-late" cx="{x:.0f}" '
                f'cy="{y:.0f}" r="24" {wait(2.8)}/>'
                + text_at(x, y + 8, "?", "wx-on wx-late", after=2.8),
                village.axis(),
            ]
        ),
    )


def color_bar(levels, unit):
    """Return the colors, with the values of the ends."""
    boxes = "".join(
        f'<rect x="{46 + 11 * i}" y="386" width="10" height="11" '
        f'fill="{color}"/>'
        for i, color in enumerate(SECTION)
    )
    end = 46 + 11 * len(SECTION) + 8
    return (
        f'<g class="wx-minor">{boxes}'
        + text_at(
            end,
            397,
            f"{levels[0]:.0f} to {levels[-1]:.0f} {unit}",
            "",
            "start",
        )
        + "</g>"
    )


def draw_sections(village):
    levels = np.geomspace(20, 2000, 16)
    charges = np.linspace(5, 65, 16)
    models = []
    with warnings.catch_warnings():
        # The first iterations are stopped on purpose.
        warnings.simplefilter("ignore", ConvergenceWarning)
        for n in (1, 2, 3, 4):
            models.append(wx.ERT(max_iter=n).fit(village.line))
    ip = wx.IP().fit(village.line)
    models.append(ip)
    for i, model in enumerate(models):
        save_section(model, "section", f"section-{i}", levels)
    save_section(ip, "ip", "polarization", charges)

    frames = []
    for i, model in enumerate(models):
        last = i == len(models) - 1
        kind = "wx-frame-last" if last else "wx-frame"
        frames.append(
            f'<g class="{kind}" {wait(0.4 + 0.8 * i)}>'
            f"{picture(f'section-{i}')}"
            + text_at(
                744,
                30,
                f"Iteration {model.n_iter_}, error "
                f"{model.misfit_:.0f}%",
                "",
                "end",
            )
            + "</g>"
        )
    left, right = village.place(72, 9), village.place(158, 14)
    rings = "".join(
        f'<circle class="wx-ring wx-late" cx="{a:.0f}" cy="{b:.0f}" '
        f'r="24" {wait(4.6 + 0.3 * i)}/>'
        + text_at(a, b + 8, "?", "wx-on wx-late", after=4.6 + 0.3 * i)
        for i, (a, b) in enumerate((left, right))
    )
    guides = village.guide(CLAY) + village.guide(WATER, 4.9)
    scene(
        "section",
        "The section under the profile, with two conductive zones.",
        "\n".join(
            [
                title("Resistivity section"),
                village.ground(),
                *frames,
                village.surface(),
                village.curve(),
                guides,
                rings,
                color_bar(levels, "ohm.m"),
                village.axis(),
            ]
        ),
    )

    a, b = left
    cross = f"M{a - 17:.0f} {b - 17:.0f} l34 34 m0 -34 l-34 34"
    scene(
        "polarization",
        "The same ground. Only the zone at 70 metres is polarized.",
        "\n".join(
            [
                title("Chargeability section"),
                village.ground(),
                picture(f"section-{len(models) - 1}"),
                f'<g class="wx-wipe">{picture("polarization")}</g>',
                '<path class="wx-scan" d="M0 166 V404"/>',
                village.surface(),
                village.curve(),
                village.guide(CLAY) + village.guide(WATER),
                f'<path class="wx-ring wx-late" d="{cross}" '
                f"{wait(3.6)}/>",
                f'<circle class="wx-ring wx-late" cx="{right[0]:.0f}" '
                f'cy="{right[1]:.0f}" r="24" {wait(4.1)}/>',
                color_bar(charges, "mV/V"),
                village.axis(),
            ]
        ),
    )
    return len(models) - 1


def draw_borehole(village, last):
    """Drill in the ground, and compare with what is really there."""

    def outline(x, depth):
        corners = [
            village.place(a, b)
            for a, b in (
                (x[0], depth[0]),
                (x[1], depth[0]),
                (x[1], depth[1]),
                (x[0], depth[1]),
            )
        ]
        path = path_of(*np.transpose(corners))
        return f'<path class="wx-true" d="{path} Z"/>'

    clay = village.place(72, 13)
    x, top = village.place(WATER)
    rest, foot = (village.place(WATER, d)[1] for d in (REST, FOOT))
    scene(
        "borehole",
        f"A borehole at {WATER} metres, in the fractured rock. The "
        "water rises in it.",
        "\n".join(
            [
                title("Borehole and true ground"),
                village.ground(),
                picture(f"section-{last}"),
                outline((60, 85), (2, 20)),
                outline((150, 165), (20, 47)),
                village.surface(),
                village.curve(),
                f'<g class="wx-drill" {wait(0.8)}>'
                f'<path class="wx-hole-wall" d="M{x:.0f} '
                f'{top - 26:.0f} V{foot:.0f}"/>'
                f'<path class="wx-hole" d="M{x:.0f} {top - 26:.0f} '
                f'V{foot:.0f}"/></g>',
                f'<rect class="wx-water wx-rise" x="{x - 5:.0f}" '
                f'y="{rest:.0f}" width="10" '
                f'height="{foot - rest:.0f}" {wait(2.8)}/>',
                text_at(
                    x + 34,
                    foot - 4,
                    f"{FOOT} m deep",
                    "wx-big wx-late",
                    "start",
                    3.6,
                ),
                text_at(*clay, "Clay", "wx-on wx-late", after=3.6),
                village.axis(),
            ]
        ),
    )


def simulate_test(flow=6):
    """A test of two days in the borehole of the village."""
    time = np.array([1, 3, 10, 30, 100, 300, 1000, 2880])
    noise = np.random.default_rng(0).normal(0, 0.05, time.size)
    fall = 7 + 2 * np.log10(time) + noise
    return pd.DataFrame({"time": time, "drawdown": fall.round(2)})


def draw_pumping():
    field = simulate_test()
    available = PUMP - REST
    test = wx.PumpingTest().fit(field, pumping_rate=6)
    flow = test.long_term_yield(available_drawdown=available, years=10)
    years = np.geomspace(1 / 525600, 10, 60)
    # A small drawdown keeps the yields under the flow of the test.
    fall = 6 / np.array(
        [test.long_term_yield(1, years=t) for t in years]
    )
    x_of = scale(years[0], 10, 80, 560, log=True)
    y_of = scale(0, 20, 62, 390)
    x, limit = x_of(years), y_of(available)
    seen = fall <= 20
    late = np.interp(available, fall, years)
    ticks = {
        "1 min": 1 / 525600,
        "1 h": 1 / 8766,
        "1 day": 1 / 365.25,
        "1 month": 1 / 12,
        "10 years": 10,
    }
    parts = [
        title("Water level for ten years"),
        *(
            text_at(
                x_of(v),
                424,
                name,
                "wx-minor" if name == "1 month" else "",
                "end" if v == 10 else "middle",
            )
            for name, v in ticks.items()
        ),
        *(
            f'<path class="wx-grid" d="M80 {y_of(v):.0f} H560"/>'
            + text_at(70, y_of(v) + 5, f"{REST + v} m", "", "end")
            for v in (0, 5, 10)
        ),
        f'<rect class="wx-dry" x="80" y="{limit:.0f}" width="480" '
        f'height="{390 - limit:.0f}"/>'
        f'<path class="wx-limit" d="M80 {limit:.0f} H740"/>',
        text_at(
            90,
            limit + 24,
            f"Pump at {PUMP} m",
            "wx-minor",
            "start",
        ),
        f'<path class="wx-bad wx-trace" pathLength="1" '
        f'd="{path_of(x[seen], y_of(fall[seen]))}" {wait(1.4)}/>'
        f'<path class="wx-line wx-trace" pathLength="1" '
        f'd="{path_of(x, y_of(fall * flow / 6))}" {wait(3)}/>'
        f'<circle class="wx-bad-end wx-pop" cx="{x_of(late):.0f}" '
        f'cy="{limit:.0f}" r="9" {wait(2.9)}/>',
        text_at(
            x_of(late) - 12,
            limit + 48,
            f"6 m3/h: dry in {365.25 * late:.0f} days",
            "wx-late",
            "end",
            3,
        ),
        *(
            f'<circle class="wx-dot wx-pop" cx="{a:.0f}" '
            f'cy="{b:.0f}" r="6" {wait(0.15 * i)}/>'
            for i, (a, b) in enumerate(
                zip(
                    x_of(field["time"] / 525960),
                    y_of(field["drawdown"]),
                    strict=True,
                )
            )
        ),
    ]
    # The borehole beside the curve, on the same scale of depth.
    level, start = y_of(fall[-1] * flow / 6), y_of(0)
    parts.append(
        text_at(
            552,
            y_of(np.interp(1 / 12, years, fall * flow / 6)) - 34,
            f"{flow:.1f} m3/h: ten years",
            "wx-late",
            "end",
            after=4.8,
        )
        + '<rect class="wx-ground" x="600" y="44" width="140" '
        'height="346"/>'
        '<rect class="wx-hole-side" x="648" y="44" width="44" '
        'height="346"/>'
        f'<rect class="wx-water wx-fall" x="650" y="{level:.0f}" '
        f'width="40" height="{390 - level:.0f}" style="--wx-from:'
        f"{(390 - start) / (390 - level):.2f};"
        'animation-delay:3s"/>'
        f'<path class="wx-limit" d="M600 {start:.0f} H740"/>'
        f'<path class="wx-pipe-in" d="M670 44 V{limit:.0f}"/>'
        f'<rect class="wx-pump" x="660" y="{limit - 6:.0f}" '
        'width="20" height="30" rx="5"/>'
    )
    scene(
        "pumping",
        "The water level in the borehole for ten years. The flow of "
        "the test empties it, a smaller one does not.",
        "\n".join(parts),
    )


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    village = Village()
    draw_profile(village)
    draw_borehole(village, draw_sections(village))
    draw_pumping()
