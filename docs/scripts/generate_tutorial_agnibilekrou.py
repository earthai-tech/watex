"""Draw the figures of the Agnibilekrou tutorial.

Run it in the folder of the data::

    python generate_tutorial_agnibilekrou.py IMAGES
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress
from pyproj import Transformer

import watex as wx
from watex.forward import LayeredEarth
from watex.plotting import shape_curve

IMAGES = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
VILLAGES = {
    "N'guessankro": "nguessankro",
    "Siakakro": "siakakro",
    "Mossikro": "mossikro",
}
AB, MN = 3000, 20
BLUE, ORANGE, GRAY = "#15458f", "#eb6834", "#52514e"


def save(figure, name):
    dress(figure)
    figure.savefig(IMAGES / name, dpi=170, bbox_inches="tight")
    plt.close(figure)


def in_km(ax):
    """Write distances from the corner: the positions are private."""
    for axis, (first, last) in (
        (ax.xaxis, ax.get_xlim()),
        (ax.yaxis, ax.get_ylim()),
    ):
        ticks = np.arange(0, last - first, 400)
        names = [f"{t / 1000:.1f}" for t in ticks]
        axis.set_ticks(first + ticks, names)
    ax.set(xlabel="Distance east (km)", ylabel="Distance north (km)")


def draw_maps(surveys):
    figure, axes = plt.subplots(
        2, 3, figsize=(17, 11), layout="constrained"
    )
    for column, (name, survey) in zip(
        axes.T, surveys.items(), strict=True
    ):
        here = survey.rename(
            columns={
                "resistivity": "Apparent resistivity (ohm.m)",
                "chargeability": "Chargeability (mV/V)",
            }
        )
        for ax, color in zip(column, here.columns[2:4], strict=True):
            wx.plot_map(
                here,
                color=color,
                log="resist" in color,
                surface=True,
                size=5,
                ax=ax,
            )
            in_km(ax)
        column[0].set_title(name, fontweight="bold")
    save(figure, "maps.png")


def draw_axes(models, places, boreholes):
    figure, axes = plt.subplots(
        1, 3, figsize=(20, 8.6), layout="constrained"
    )
    for ax, (name, model) in zip(axes, models.items(), strict=True):
        model.plot(ax, max_chance=0.3, size=5)
        xlim, ylim = ax.get_xlim(), ax.get_ylim()
        here = places[places["sounding"].str.startswith(name)]
        ax.plot(
            here["easting"],
            here["northing"],
            "s",
            color="white",
            mec="black",
            ms=9,
            zorder=6,
            label="Sounding",
        )
        for _, row in here.iterrows():
            ax.annotate(
                row["sounding"].split()[-1],
                (row["easting"], row["northing"]),
                xytext=(8, -13),
                textcoords="offset points",
                fontsize=9,
                bbox={"fc": "white", "ec": "none", "pad": 1},
                zorder=6,
            )
        x, y = boreholes["easting"], boreholes["northing"]
        inside = x.between(*xlim) & y.between(*ylim)
        if inside.any():
            ax.plot(
                x[inside],
                y[inside],
                "o",
                color="black",
                mec="white",
                ms=11,
                zorder=6,
                label="Borehole",
            )
        ax.set(xlim=xlim, ylim=ylim)
        in_km(ax)
        ax.set_title(name, fontweight="bold")
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.12),
            ncols=2,
            fontsize=9,
            frameon=False,
        )
    save(figure, "axes.png")


def draw_profiles():
    lines = wx.read_profiles("profiles.csv")
    figure, axes = plt.subplots(
        1, 2, figsize=(13, 4.8), layout="constrained"
    )
    for ax, site in zip(
        axes, ("Kouassiandrekro", "Agnibilekrou"), strict=True
    ):
        pair = [n for n in lines if n.startswith(site)]
        for name, color in zip(pair, (BLUE, ORANGE), strict=True):
            line = lines[name]
            erp = wx.ResistivityProfiling().fit(line)
            label = name.removeprefix(site).strip()
            ax.semilogy(
                line["station"],
                line["resistivity"],
                "o-",
                color=color,
                ms=4,
                lw=2,
                label=label,
            )
            ax.plot(
                erp.station_,
                erp.resistivity_ / 1.12,
                "^",
                color=color,
                ms=11,
                mec="white",
            )
        ax.set_title(site, fontweight="bold")
        ax.set(xlabel="Station (m)", ylabel="Resistivity (ohm.m)")
        ax.yaxis.set_major_formatter("{x:g}")
        ax.yaxis.set_minor_formatter("{x:g}")
        ax.tick_params(axis="y", which="minor", labelsize=8)
        ax.grid(which="both", alpha=0.25)
        ax.legend()
    save(figure, "profiles.png")


def draw_soundings():
    soundings = wx.read_soundings("soundings.csv")
    names = [n for n in soundings if n.startswith(tuple(VILLAGES))]
    names.sort(key=lambda n: (n.split()[0], n))
    figure, axes = plt.subplots(
        2, 5, figsize=(17, 7.6), layout="constrained", sharex=True
    )
    fine = np.geomspace(1.5, 300, 80)
    every = pd.concat([soundings[name] for name in names])
    for ax, name in zip(axes.flat, names, strict=True):
        curve = soundings[name]
        for n, color in ((3, ORANGE), (4, BLUE)):
            model = wx.VerticalSounding(n_layers=n, error=0.1)
            model.fit(curve)
            earth = LayeredEarth(model.resistivity_, model.thickness_)
            ax.loglog(
                fine,
                earth.response(fine),
                color=color,
                lw=2,
                label=f"WATex, {n} layers",
            )
        ax.plot(
            curve["ab2"],
            curve["resistivity"],
            "o",
            color="black",
            ms=4,
            label="Measured",
        )
        ax.set_title(name, fontsize=11)
        ax.grid(which="both", alpha=0.2)
        shape_curve(ax, every["ab2"], every["resistivity"])
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter("{x:g}")
        ax.xaxis.set_minor_formatter("")
    axes[0, 0].legend(fontsize=9)
    figure.supxlabel("AB/2 (m)")
    figure.supylabel("Apparent resistivity (ohm.m)")
    save(figure, "soundings.png")


def draw_flows(boreholes):
    figure, ax = plt.subplots(figsize=(8.5, 5), layout="constrained")
    styles = {
        "SCHISTE ARDOISE": ("Schist", BLUE, "o"),
        "GRANITE": ("Granite", ORANGE, "D"),
    }
    for rock, (label, color, marker) in styles.items():
        here = boreholes[boreholes["formation"] == rock]
        ax.scatter(
            here["weathered"],
            here["flow"].fillna(0),
            s=55,
            color=color,
            marker=marker,
            edgecolor="white",
            label=label,
        )
    ax.axhline(1, color=GRAY, ls="--", lw=1)
    ax.text(76, 1.15, "1 m³/h", ha="right", color=GRAY)
    ax.set(
        xlabel="Thickness of the weathered zone (m)",
        ylabel="Flow (m³/h)",
    )
    ax.grid(alpha=0.25)
    ax.legend()
    save(figure, "flows.png")


def draw_inflows(schist):
    figure, axes = plt.subplots(
        1, 2, figsize=(14, 6.4), layout="constrained"
    )
    for ax, below in zip(axes, ("ground", "weathered"), strict=True):
        wx.InflowDepth(below=below).fit(schist).plot(ax)
    save(figure, "inflows.png")


def draw_decision(model, places):
    figure, ax = plt.subplots(figsize=(9.5, 9), layout="constrained")
    model.plot(
        ax,
        kinds="conductive",
        max_chance=0.3,
        surface=False,
        color="resistivity",
        size=9,
        crs=32630,
        background="satellite",
    )
    here = places[places["sounding"].str.startswith("N'guess")]
    ax.plot(
        here["easting"],
        here["northing"],
        "s",
        color="white",
        mec="black",
        ms=9,
        label="Sounding",
        zorder=6,
    )
    texts = [
        ("First: a sounding,\nthen a borehole", (-20, -95)),
        ("Later: longer lines", (15, 38)),
        ("Later: longer lines", (25, -55)),
    ]
    for (_, site), (text, shift) in zip(
        model.sites_.head(3).iterrows(), texts, strict=True
    ):
        ax.annotate(
            text,
            (site["easting"], site["northing"]),
            xytext=shift,
            textcoords="offset points",
            fontweight="bold",
            ha="center",
            arrowprops={"arrowstyle": "-", "color": "white", "lw": 2},
            bbox={"fc": "white", "ec": ORANGE, "pad": 4},
            zorder=8,
        )
    in_km(ax)
    ax.legend(loc="upper left", fontsize=9)
    save(figure, "decision.png")


def main():
    """Draw all the figures."""
    surveys = {
        name: wx.read_gradient(f"{file}_map.csv", ab=AB, mn=MN)
        for name, file in VILLAGES.items()
    }
    models = {
        n: wx.ResistivityMap().fit(s) for n, s in surveys.items()
    }
    places = pd.read_csv("sounding_places.csv")
    boreholes = wx.read_boreholes("boreholes.csv", west=True)
    to_utm = Transformer.from_crs(4326, 32630, always_xy=True)
    boreholes["easting"], boreholes["northing"] = to_utm.transform(
        boreholes["longitude"], boreholes["latitude"]
    )
    draw_maps(surveys)
    draw_axes(models, places, boreholes)
    draw_profiles()
    draw_soundings()
    draw_flows(boreholes)
    schist = boreholes["formation"].str.contains("SCHISTE")
    draw_inflows(boreholes[schist])
    draw_decision(models["N'guessankro"], places)


if __name__ == "__main__":
    main()
