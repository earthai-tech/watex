"""Compare ERT with the resistivity measured inside real ground.

At two sites, a probe was pushed in the ground on the line of an ERT.
It measured the resistivity each 1 or 2 centimetres. The sections are
calculated with the values that WATex proposes, without the probes.
Then the two are compared, over the thickness of each block.

- Belgium: Vrancken, Paepen and Hermans (2026), CC BY 4.0. Get ERT.dat
  and DP_R.xzr from https://doi.org/10.5281/zenodo.20792093.
- Spiekeroog, Germany: Grünenbaum and others (2023). Get and unpack
  Spiekeroog_ERT_DP.zip from https://doi.org/10.5281/zenodo.7531155.

Put all in one folder. The calculation takes about 20 minutes, nearly
all of it for the ranges.

    python docs/scripts/check_real_boreholes.py folder
"""

import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress
from scipy.stats import spearmanr

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"
LIMITS = [0, 5, 10, 20, 40]


def read_belgium(folder):
    """Return the ERT file and the probes."""
    probes = pd.read_csv(
        folder / "DP_R.xzr",
        sep=r"\s+",
        names=["x", "elevation", "probe"],
    )
    probes["depth"] = -probes["elevation"]
    return folder / "ERT.dat", probes[["x", "depth", "probe"]]


def read_spiekeroog(folder):
    """Return the ERT file and the probes, with their place on it."""
    folder = folder / "Spiekeroog_ERT_DP"
    places = pd.read_csv(
        folder / "DP" / "DP_2019_locations.txt", sep="\t"
    )
    line = [
        pd.read_csv(folder / "ERT" / "Positions" / name, header=None)
        for name in (
            "Geoelectric_2019_cross_intertidal.txt",
            "Geoelectric_2019__cross_upper_beach.txt",
        )
    ]
    line = pd.concat(line)[[2, 1]].to_numpy(float)
    way = line[-1] - line[0]
    way /= np.hypot(*way)
    along = (places[["x", "y"]].to_numpy(float) - line[0]) @ way
    # The conductivity, two columns for each probe.
    table = pd.read_csv(
        folder / "DP" / "DP_2019_EC_profiles.txt",
        sep="\t",
        skiprows=1,
    ).apply(pd.to_numeric, errors="coerce")
    probes = []
    for i, x in enumerate(along):
        depth, value = table.iloc[:, 2 * i], table.iloc[:, 2 * i + 1]
        probe = pd.DataFrame(
            {"x": x, "depth": depth, "probe": 1000 / value}
        )
        probes.append(probe[value > 0].dropna())
    name = "spiekeroog2019UBIT-processed.dat"
    return folder / "ERT" / "processedData" / name, pd.concat(probes)


SITES = {"Belgium": read_belgium, "Spiekeroog": read_spiekeroog}


def invert(site, folder):
    """Return the section and its range."""
    path, _ = SITES[site](folder)
    with tempfile.TemporaryDirectory() as place:
        # The files of BERT that end with .dat are not of Res2dinv.
        copy = Path(place) / "line.data"
        shutil.copy(path, copy)
        ert = wx.ERT().fit(copy)
    misfit = ert.misfit_
    return misfit, ert.explore(random_state=0).section_


def compare(section, probes):
    """Return the probe and the ERT at each block along the probes."""
    depths = np.sort(section["depth"].unique())
    edges = [0]
    for depth in depths:
        edges.append(2 * depth - edges[-1])
    rows = []
    for x, probe in probes.groupby("x"):
        step = np.median(np.diff(np.sort(probe["depth"].unique())))
        for depth, top, bottom in zip(
            depths, edges[:-1], edges[1:], strict=True
        ):
            inside = probe["depth"].between(top, bottom)
            # The probe must cross at least 80 percent of the block.
            if inside.sum() * step < 0.8 * (bottom - top):
                continue
            level = section[section["depth"] == depth].sort_values("x")
            row = {"x": x, "depth": depth}
            row["probe"] = np.exp(
                np.log(probe.loc[inside, "probe"]).mean()
            )
            for name in ("resistivity", "low", "high"):
                row[name] = np.exp(
                    np.interp(x, level["x"], np.log(level[name]))
                )
            rows.append(row)
    table = pd.DataFrame(rows)
    gap = np.log(table["resistivity"] / table["probe"])
    table["factor"] = np.exp(gap.abs())
    table["held"] = table["probe"].between(table["low"], table["high"])
    table["level"] = pd.cut(table["depth"], LIMITS)
    return table


def tell(table):
    """Return the numbers of the page."""
    return pd.Series(
        {
            "blocks": len(table),
            "usual factor": table["factor"].median(),
            "within 2": (table["factor"] < 2).mean(),
            "in the range": table["held"].mean(),
            "high / low": (table["high"] / table["low"]).median(),
        }
    ).round(2)


def draw(sections, probes):
    """Draw the sections with the probes, and three profiles."""
    figure = plt.figure(figsize=(9.5, 9), layout="constrained")
    top, low = figure.subfigures(2, 1, height_ratios=(1.25, 1))
    axes = top.subplots(2, 1)
    norm = plt.matplotlib.colors.LogNorm(1, 20)
    for ax, site in zip(axes, sections, strict=True):
        section = sections[site]
        shape = section.pivot(
            index="depth", columns="x", values="resistivity"
        )
        ax.pcolormesh(
            shape.columns, shape.index, shape, norm=norm, cmap="turbo"
        )
        for x, probe in probes[site].groupby("x"):
            width = 0.012 * np.ptp(section["x"])
            strip = probe["probe"].to_numpy()[:, None]
            image = ax.pcolormesh(
                [x - width / 2, x + width / 2],
                np.append(probe["depth"], probe["depth"].iloc[-1]),
                strip,
                norm=norm,
                cmap="turbo",
            )
            ax.plot(
                x + width / 2 * np.array([-1, -1, 1, 1]),
                probe["depth"].max() * np.array([0, 1, 1, 0]),
                color="black",
                lw=1.2,
            )
        ax.set(
            title=site,
            ylim=(36, 0),
            xlabel="Distance (m)",
            ylabel="Depth (m)",
        )
    top.colorbar(image, ax=axes, label="Resistivity (ohm.m)")
    chosen = [("Belgium", 100), ("Belgium", 250), ("Spiekeroog", 223)]
    for ax, (site, near) in zip(
        low.subplots(1, 3), chosen, strict=True
    ):
        places = probes[site]["x"].unique()
        x = places[np.abs(places - near).argmin()]
        probe = probes[site][probes[site]["x"] == x]
        section = sections[site]
        column = section["x"].unique()
        column = column[np.abs(column - x).argmin()]
        ert = section[section["x"] == column]
        ax.fill_betweenx(
            ert["depth"],
            ert["low"],
            ert["high"],
            color="C0",
            alpha=0.2,
            label="Range of WATex",
        )
        ax.plot(probe["probe"], probe["depth"], color="0.45", lw=0.8)
        ax.plot([], [], color="0.45", label="Probe in the ground")
        ax.plot(ert["resistivity"], ert["depth"], "C0", label="WATex")
        ax.set(
            xscale="log",
            xlim=(0.6, 60),
            ylim=(32, 0),
            title=f"{site}, {x:.0f} m",
            xlabel="Resistivity (ohm.m)",
            ylabel="Depth (m)",
        )
    ax.legend(loc="lower right", fontsize=8)
    dress(figure)
    path = IMAGES / "user_guide" / "real_boreholes.png"
    figure.savefig(path, dpi=150, bbox_inches="tight")


def main():
    folder = Path(sys.argv[1])
    with ProcessPoolExecutor(2) as pool:
        found = pool.map(invert, SITES, [folder] * len(SITES))
        found = dict(zip(SITES, found, strict=True))
    probes = {site: read(folder)[1] for site, read in SITES.items()}
    for site, (misfit, section) in found.items():
        table = compare(section, probes[site])
        rank = spearmanr(table["probe"], table["resistivity"])[0]
        print(
            f"\n{site}: misfit {misfit:.1f} %, "
            f"{probes[site]['x'].nunique()} probes, "
            f"rank correlation {rank:.2f}"
        )
        print(tell(table).to_string())
        print(table.groupby("level", observed=True).apply(tell))
    draw({site: one[1] for site, one in found.items()}, probes)


if __name__ == "__main__":
    main()
