"""Draw the plots of the home gallery that use field measurements.

The data of Gbalo and Hongliu come with WATex. Get the others, all
open and CC BY 4.0, and put them in one folder:

- chile: SR01_Dip-dip.txt and FSR_GPS_diferencial_2019.txt of
  https://doi.org/10.5281/zenodo.3784833 (Yanez et al., 2020)
- belgium: ERT.dat and DP_R.xzr of
  https://doi.org/10.5281/zenodo.20792093 (Vrancken et al., 2026)
- wipp: the folder WIPP/3D of Numerical.zip, of
  https://doi.org/10.5281/zenodo.20349858 (Yuan and Yin, 2026)
- landfill: the folder data of heferlbach_202010.zip, of
  https://doi.org/10.5281/zenodo.5788393 (Steiner et al., 2022)
- cave: the folder data_published of data_AWatlet_HESS.zip, of
  https://doi.org/10.5281/zenodo.1158631 (Watlet et al., 2018)

The calculation takes about 20 minutes. With names, only these plots
are drawn::

    python docs/scripts/generate_home_gallery_field.py folder [name]
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from check_blast_law import SITES as BLASTS
from check_blast_law import read as read_blasts
from check_real_boreholes import compare, invert, read_belgium
from check_real_landfill import PITS, read_line
from check_real_long_line import SETTINGS, read_san_ramon
from check_zone_watch import YEAR, find_files, follow, join, leak
from generate_home_figures import path_of, scale, text_at, wait
from generate_home_gallery import (
    LEFT,
    RIGHT,
    picture,
    rows,
    save_picture,
    save_section,
    write,
)
from matplotlib.colors import BoundaryNorm

import watex as wx
from watex.plotting._depths import section_colors


def trace(kind, x, y, after=0):
    """Return a line that is drawn from its start."""
    return (
        f'<path class="{kind} wx-trace" pathLength="1" '
        f'd="{path_of(x, y)}" {wait(after)}/>'
    )


def closed(x, y):
    """Return the path of an area."""
    return path_of(x, y) + " Z"


# --- With the data of WATex ------------------------------------------


def draw_profile():
    """The line of Gbalo, with the place where nobody may drill."""
    line = wx.datasets.load_gbalo(line=3)
    erp = wx.ResistivityProfiling(constraints={360: "waste site"})
    erp.fit(line)
    found = erp.interpret().anomalies
    to_x = scale(296, 444, LEFT, RIGHT)
    to_y = scale(20, 180, 262, 44)
    x, y = to_x(line["station"]), to_y(line["resistivity"])
    parts = [
        text_at(LEFT, 22, "Resistivity (ohm.m)", "", "start"),
        *rows(to_y, (50, 100, 150)),
        *(text_at(to_x(v), 288, f"{v} m") for v in (300, 350, 400)),
    ]
    for place in found.itertuples():
        kind = "wx-band-found" if place.free else "wx-known"
        width = to_x(place.end) - to_x(place.start)
        parts.append(
            f'<rect class="{kind} wx-late" x="{to_x(place.start):.0f}"'
            f' y="44" width="{width:.0f}" height="218" '
            f"{wait(2.2)}/>"
        )
    parts.append(trace("wx-line", x, y))
    parts += [
        f'<circle class="wx-dot wx-pop" cx="{a:.0f}" cy="{b:.0f}" '
        f'r="5" {wait(0.1 * i)}/>'
        for i, (a, b) in enumerate(zip(x, y, strict=True))
    ]
    best = found.loc[found["station"] == erp.station_].iloc[0]
    a, b = to_x(best["station"]), to_y(best["resistivity"])
    parts += [
        f'<circle class="wx-best wx-drop" cx="{a:.0f}" cy="{b:.0f}" '
        f'r="9" {wait(2.8)}/>',
        text_at(a, b + 32, f"{erp.station_:.0f} m", "wx-big wx-late"),
        text_at(to_x(360), 64, "Waste site", "wx-late", after=2.4),
    ]
    write(
        "profile",
        "The profile of Gbalo. Its lowest value is on a waste site, "
        f"so the station is at {erp.station_:.0f} m.",
        parts,
    )


ROCKS = {
    "coal": "#262b30",
    "carbonaceous mudstone": "#555d60",
    "mudstone": "#8b9484",
    "siltstone": "#c8b48f",
    "fine-grained sandstone": "#edd08d",
    "medium-grained sandstone": "#e0b76a",
    "coarse-grained sandstone": "#cfae6d",
}


def draw_log():
    """A borehole of the Hongliu mine, with its rocks and two logs."""
    table = wx.datasets.load_hongliu()
    holes = wx.Boreholes({"logs": table}).tables["logs"]
    top, foot = 440, 700
    hole = holes[holes["hole"] == "H604"].sort_values("from")
    hole = hole[hole["to"] > top]
    hole = hole[hole["from"] < foot]
    head = hole["from"].clip(lower=top).to_numpy()
    low = hole["to"].clip(upper=foot).to_numpy()
    to_y = scale(top, foot, 40, 284)
    parts = [
        text_at(105, 24, "Rock"),
        text_at(236, 24, "Resistivity"),
        text_at(388, 24, "Natural gamma"),
        *(
            f'<path class="wx-grid" d="M150 {to_y(v):.0f} H{RIGHT}"/>'
            + text_at(LEFT, to_y(v) + 5, f"{v} m", "", "end")
            for v in (450, 500, 550, 600, 650, 700)
        ),
    ]
    coal = (hole["strata"] == "coal").to_numpy()
    thick = coal & (low - head > 2)
    for a, b, rock in zip(head, low, hole["strata"], strict=True):
        parts.append(
            f'<rect x="64" y="{to_y(a):.1f}" width="82" '
            f'height="{to_y(b) - to_y(a) + 0.3:.1f}" '
            f'fill="{ROCKS[rock]}"/>'
        )
    parts += [
        f'<rect class="wx-band-found wx-stay wx-late" x="150" '
        f'y="{to_y(a):.1f}" width="{RIGHT - 150}" '
        f'height="{to_y(b) - to_y(a):.1f}" {wait(2.4)}/>'
        for a, b in zip(head[thick], low[thick], strict=True)
    ]
    depths = to_y(np.column_stack([head, low]).ravel())
    for kind, name, ends, sides in (
        ("wx-line", "resistivity", (8, 48), (162, 310)),
        ("wx-bad", "natural_gamma", (0, 21), (322, 460)),
    ):
        to_x = scale(*ends, *sides)
        value = np.repeat(hole[name].to_numpy(), 2)
        parts.append(
            trace(f"{kind} wx-thin", to_x(value), depths, 0.3)
        )
    write(
        "log",
        "The rocks of a borehole with its resistivity and its "
        "natural gamma. The coal shows on both.",
        parts,
    )


def draw_blast():
    """Fourteen blasts of a coal mine, and the speed to expect."""
    known = read_blasts(BLASTS["India"])
    law = wx.BlastVibration().fit(known)
    seen = law.blasts_
    limit = law.rules_.speed
    far = 300
    answer = law.max_charge(far).iloc[0]
    apart = np.geomspace(9, 60, 30)
    table = law.predict(apart, np.ones(30))
    to_x = scale(9, 60, LEFT, RIGHT, log=True)
    to_y = scale(1, 100, 262, 40, log=True)
    x = to_x(apart)
    band = closed(
        np.r_[x, x[::-1]],
        to_y(
            np.r_[
                table["speed_low"],
                table["speed_high"].to_numpy()[::-1],
            ]
        ),
    )
    parts = [
        text_at(LEFT, 22, "Speed of the ground (mm/s)", "", "start"),
        *rows(to_y, (1, 10, 100)),
        f'<path class="wx-area" d="{band}" {wait(1.6)}/>',
        trace("wx-line", x, to_y(table["speed"]), 0.8),
        f'<path class="wx-limit" d="M{LEFT} {to_y(limit):.0f} '
        f'H{RIGHT}"/>',
        *(
            f'<circle class="wx-dot wx-pop" cx="{to_x(a):.0f}" '
            f'cy="{to_y(b):.0f}" r="5" {wait(0.06 * i)}/>'
            for i, (a, b) in enumerate(
                zip(
                    seen["scaled_distance"], seen["speed"], strict=True
                )
            )
        ),
        *(text_at(to_x(v), 288, f"{v}") for v in (10, 20, 50)),
        text_at(
            to_x(31), 288, "Distance / √charge", "wx-minor", "middle"
        ),
        text_at(
            RIGHT,
            62,
            f"{answer['charge']:.0f} kg at {far} m",
            "wx-big wx-late",
            "end",
            2.6,
        ),
    ]
    write(
        "blast",
        f"The speed of the ground in {len(seen)} blasts, and the "
        f"charge that stays under {limit:.0f} mm/s at {far} m.",
        parts,
    )


# --- With open data --------------------------------------------------


def fit_hills(folder):
    line, _ = read_san_ramon(folder / "chile")
    return wx.ERT(**SETTINGS).fit(line)


def draw_hills(ert):
    """A long line over the San Ramon fault, at the true scale."""
    ground = ert.survey_.electrodes
    heights = (690, 1010)
    long = ground["x"].max()
    tall = (RIGHT - 16) * np.ptp(heights) / long
    levels = [10, 14, 20, 28, 40, 56, 80, 112, 160, 224, 320]
    save_section(
        ert,
        "section",
        "hills",
        (RIGHT - 16, tall),
        (0, long),
        heights,
        levels=levels,
    )
    to_x = scale(0, long, 16, RIGHT)
    to_y = scale(*heights, 62 + tall, 62)
    x, y = to_x(ground["x"]), to_y(ground["elevation"])
    rise = np.ptp(ground["elevation"])
    bar = section_colors(levels)[0](np.linspace(0, 1, 12))
    parts = [
        text_at(16, 24, "Resistivity", "", "start"),
        f'<path class="wx-ground" d="{path_of(x, y)} '
        f'V{62 + tall:.0f} H16 Z"/>',
        '<g class="wx-wipe">'
        f"{picture('hills', 16, 62, RIGHT - 16, tall)}</g>",
        f'<path class="wx-soil" d="{path_of(x, y)}"/>',
        *(
            f'<circle class="wx-best wx-pop" cx="{a:.0f}" '
            f'cy="{b:.0f}" r="2.5" {wait(0.03 * i)}/>'
            for i, (a, b) in enumerate(zip(x, y, strict=True))
        ),
        *(
            text_at(to_x(v), 84 + tall, f"{v} m")
            for v in (200, 400, 600, 800)
        ),
        *(
            f'<rect x="{16 + 12 * i}" y="270" width="11" height="12" '
            f'fill="{plt.matplotlib.colors.to_hex(color)}"/>'
            for i, color in enumerate(bar)
        ),
        text_at(168, 281, "10 to 320 ohm.m", "", "start"),
        text_at(
            RIGHT,
            24,
            f"{rise:.0f} m of relief",
            "wx-big wx-late",
            "end",
            2.6,
        ),
    ]
    write(
        "hills",
        f"The section of a line of {long:.0f} m that climbs "
        f"{rise:.0f} m.",
        parts,
    )


def fit_probe(folder):
    _, section = invert("Belgium", folder / "belgium")
    return section, read_belgium(folder / "belgium")[1]


def draw_probe(found):
    """What WATex calculates, against a probe in the ground."""
    section, probes = found
    table = compare(section, probes)
    places = probes["x"].unique()
    near = places[np.abs(places - 100).argmin()]
    probe = probes[(probes["x"] == near) & (probes["depth"] < 32)]
    probe = probe.groupby((probe["depth"] / 0.25).round() * 0.25)[
        "probe"
    ].median()
    column = section["x"].unique()
    column = column[np.abs(column - near).argmin()]
    ert = section[section["x"] == column].sort_values("depth")
    ert = ert[ert["depth"] < 32]
    # The depth is the long side, so the drawing uses all its place.
    to_x = scale(0, 32, LEFT, RIGHT)
    to_y = scale(0.5, 60, 262, 44, log=True)
    depth = to_x(ert["depth"].to_numpy())
    band = closed(
        np.r_[depth, depth[::-1]],
        to_y(np.r_[ert["high"], ert["low"].to_numpy()[::-1]]),
    )
    held = table["held"].mean()
    parts = [
        text_at(LEFT, 22, "Resistivity (ohm.m)", "", "start"),
        *rows(to_y, (1, 3, 10, 30)),
        *(
            text_at(
                to_x(v),
                288,
                f"{v} m" + " deep" * (v == 30),
                "",
                "end" if v == 30 else "middle",
            )
            for v in (0, 10, 20, 30)
        ),
        f'<path class="wx-range wx-late" d="{band}" {wait(1.8)}/>',
        trace("wx-line", depth, to_y(ert["resistivity"]), 0.2),
        trace("wx-bad wx-thin", to_x(probe.index), to_y(probe), 2.4),
        text_at(
            LEFT + 10,
            62,
            f"{held:.0%} of {len(table)} blocks inside",
            "wx-big wx-late",
            "start",
            4.2,
        ),
    ]
    write(
        "probe",
        "The resistivity of WATex with its range, and the one that a "
        "probe measured in the ground.",
        parts,
    )


def fit_volume(folder):
    site = wx.read_ert3d(folder / "wipp" / "WIPP-3D.dat")
    ert = wx.ERT3D(style="blocky", error=0.02).fit(site)
    return ert.block_, len(site.data)


def draw_volume(found):
    """The maps of a volume at four depths, one over the other."""
    block, count = found
    levels = [20, 30, 45, 65, 90, 130, 190, 280, 400, 600]
    colors, _ = section_colors(levels)
    norm = BoundaryNorm(levels, len(levels) + 1, extend="both")
    x, y = np.arange(0.75, 75, 1.5), np.arange(0.75, 45, 1.5)
    depths = (1, 4, 7, 11)
    maps = np.full((len(depths), y.size, x.size), np.nan)
    for j, north in enumerate(y):
        for i, east in enumerate(x):
            try:
                under = block.at(east, north)
            except wx.exceptions.SurveyError:
                continue  # Far from the electrodes.
            maps[:, j, i] = np.exp(
                np.interp(
                    depths,
                    under["depth"],
                    np.log(under["resistivity"]),
                )
            )
    parts = []
    # From the deepest to the highest, so each one covers the next.
    for k in reversed(range(len(depths))):
        figure = plt.figure(figsize=(5, 3))
        ax = figure.add_axes((0, 0, 1, 1))
        ax.pcolormesh(x, y, maps[k], cmap=colors, norm=norm)
        ax.set_axis_off()
        save_picture(figure, f"volume-{k}")
        top = 40 + 56 * k
        name = f"_static/home/gallery-volume-{k}.webp"
        parts.append(
            f'<g class="wx-drop" {wait(0.3 + 0.5 * (3 - k))}>'
            f'<g transform="matrix(1 0 -0.6 0.42 122 {top})">'
            f'<image href="{name}" width="280" height="180" '
            'preserveAspectRatio="none"/>'
            '<rect class="wx-edge" width="280" height="180"/></g>'
            + text_at(
                408, top + 14, f"{depths[k]} m", "wx-big", "start"
            )
            + "</g>"
        )
    parts.append(text_at(16, 24, "Resistivity", "", "start"))
    parts.append(text_at(408, 24, "Depth", "", "start"))
    write(
        "volume",
        f"Four maps of a volume, from {count} measurements.",
        parts,
    )


def fit_landfill(folder):
    line = read_line(folder / "landfill" / "data", 2)
    return wx.IP().fit(line)


def draw_landfill(ip):
    """The section of a landfill, with the pits."""
    ground = ip.survey_.electrodes
    long = ground["x"].max()
    high = ground["elevation"].max() + 0.6
    heights = (high - 12, high)
    levels = [10, 14, 20, 28, 40, 56, 80, 112, 160]
    size = (RIGHT - 16, 176)
    save_section(
        ip,
        "section",
        "landfill",
        size,
        (0, long),
        heights,
        levels=levels,
    )
    to_x = scale(0, long, 16, RIGHT)
    to_y = scale(*heights, 56 + size[1], 56)
    x, y = to_x(ground["x"]), to_y(ground["elevation"])
    parts = [
        text_at(16, 24, "Resistivity", "", "start"),
        f'<path class="wx-ground" d="{path_of(x, y)} V232 H16 Z"/>',
        f'<g class="wx-wipe">{picture("landfill", 16, 56, *size)}</g>',
        f'<path class="wx-soil" d="{path_of(x, y)}"/>',
    ]
    for i, pit in enumerate(PITS[PITS["line"] == 2].itertuples()):
        top = np.interp(pit.x, ground["x"], ground["elevation"])
        a = to_x(pit.x)
        parts.append(
            f'<g class="wx-drill" {wait(2.8 + 0.5 * i)}>'
            f'<path class="wx-hole-wall" d="M{a:.0f} '
            f'{to_y(top) - 10:.0f} V{to_y(top - pit.bottom):.0f}"/>'
            f'<path class="wx-hole" d="M{a:.0f} {to_y(top) - 10:.0f} '
            f'V{to_y(top - pit.bottom) - 3:.0f}"/></g>'
        )
    parts += [
        *(text_at(to_x(v), 256, f"{v} m") for v in (25, 50, 75, 100)),
        text_at(
            RIGHT,
            24,
            "Three pits, 4.2 to 4.3 m",
            "wx-big wx-late",
            "end",
            4.2,
        ),
    ]
    write(
        "landfill",
        "The resistivity of a landfill, and the pits that "
        "reached the bottom of the waste.",
        parts,
    )


def fit_watch(folder):
    files = find_files(folder / "cave" / "data_published")
    dates = list(files)
    parts = [
        {d: files[d] for d in (dates[0], *dates[1 + k :: 4])}
        for k in range(4)
    ]
    lapse = join([follow(part) for part in parts])
    zone = {"z": (20, 25, 0.5, 3)}
    wet = leak(lapse, files, 20, 80, 120, len(dates) - 120)
    return {
        name: wx.ZoneWatch(zone, n_normal=YEAR).fit(data).history_
        for name, data in (("real", lapse), ("leak", wet))
    }


def draw_watch(found):
    """Two real years above a cave, then a leak put in the data."""
    real, wet = found["real"], found["leak"]
    if (real["state"] == "alarm").any():
        raise RuntimeError("The text of the home page is not true")
    when = pd.to_datetime(real["date"])
    day = (when - when.iloc[0]).dt.total_seconds() / 86400
    to_x = scale(0, day.iloc[-1], LEFT, RIGHT)
    to_y = scale(-80, 70, 262, 40)
    x = to_x(day)
    low, high = to_y(real[["low", "high"]].iloc[-1])
    late = wet["state"].isin(("watch", "alarm")).to_numpy()
    first = wet.index[wet["state"] == "alarm"][0]
    start = np.flatnonzero(late)[0] - 1
    parts = [
        text_at(LEFT, 22, "Change (%)", "", "start"),
        f'<rect class="wx-ground" x="{LEFT}" y="{high:.0f}" '
        f'width="{RIGHT - LEFT}" height="{low - high:.0f}"/>',
        *rows(to_y, (-50, 0, 50)),
        *(
            text_at(
                to_x((pd.Timestamp(date) - when.iloc[0]).days),
                288,
                name,
            )
            for date, name in (
                ("2015-09-01", "2015"),
                ("2016-06-15", "2016"),
                ("2017-02-01", "2017"),
            )
        ),
        text_at(LEFT + 200, low - 10, "Usual range", "", "start"),
        trace("wx-line wx-thin", x, to_y(real["difference"])),
        trace(
            "wx-bad",
            x.iloc[start:],
            to_y(wet["difference"].iloc[start:]),
            2.4,
        ),
        f'<circle class="wx-best wx-pop" cx="{x.loc[first]:.0f}" '
        f'cy="{to_y(wet.loc[first, "difference"]):.0f}" r="8" '
        f"{wait(3.4)}/>",
        text_at(
            x.loc[first] - 14,
            to_y(-66),
            "Alarm",
            "wx-big wx-late",
            "end",
            3.6,
        ),
    ]
    write(
        "watch",
        "Nearly two years above a cave, in their usual range, and "
        "the alarm when a leak is added.",
        parts,
    )


OPEN = {
    "hills": (fit_hills, draw_hills),
    "probe": (fit_probe, draw_probe),
    "volume": (fit_volume, draw_volume),
    "landfill": (fit_landfill, draw_landfill),
    "watch": (fit_watch, draw_watch),
}


def main(folder, *names):
    """Draw the plots, or only those with these names."""
    names = names or ("profile", "log", "blast", *OPEN)
    with ProcessPoolExecutor(4) as pool:
        fits = {
            name: pool.submit(OPEN[name][0], Path(folder))
            for name in names
            if name in OPEN
        }
        for name in names:
            if name in OPEN:
                OPEN[name][1](fits[name].result())
            else:
                globals()[f"draw_{name}"]()


if __name__ == "__main__":
    main(*sys.argv[1:])
