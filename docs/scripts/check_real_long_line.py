"""Test long lines with topography on published measurements.

Two lines with open data, CC BY 4.0. Download these files, and give
the folder that has them:

- the San Ramon fault in Chile (Yanez and others, 2020), 940 m with
  154 m of relief: SR01_Dip-dip.txt and FSR_GPS_diferencial_2019.txt
  of https://doi.org/10.5281/zenodo.3784833
- Hartousov in the Czech Republic (Nickschick and others, 2019),
  744 m with 146 electrodes: P2_Hartousov.ohm of
  https://doi.org/10.5281/zenodo.3485127

With pyGIMLi, the same lines are inverted with it too:

    python check_real_long_line.py folder
"""

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress
from scipy.spatial import cKDTree

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"
SETTINGS = {"error": "auto", "flatness": 2}


def read_san_ramon(folder):
    """The line with its topography, and the same on flat ground."""
    table = pd.read_csv(
        folder / "SR01_Dip-dip.txt",
        sep="\t",
        encoding="latin-1",
        index_col=False,
    )
    # Ten readings each: those that change too much are left out.
    good = table[table["Var(%)"] < 50]
    print(f"San Ramon: {len(good)} of {len(table)} measurements")
    line = pd.DataFrame({k: good[f"{k.upper()}(x)"] for k in "abmn"})
    line["resistance"] = good["R(O)"]
    gps = pd.read_csv(
        folder / "FSR_GPS_diferencial_2019.txt", sep="\t"
    )
    gps = gps.dropna(subset=["Z"]).drop_duplicates("ID")
    ground = pd.DataFrame(
        {"x": 20.0 * np.arange(len(gps)), "elevation": gps["Z"]}
    )
    flat = wx.ElectricalSurvey(line.reset_index(drop=True))
    return flat.with_topography(ground), flat


def read_hartousov(folder):
    """The line with its topography, and the same on flat ground."""
    line = wx.read_ert(folder / "P2_Hartousov.ohm")
    table = line.data
    current = table[["a", "b"]]
    voltage = table[["m", "n"]]
    apart = current.max(axis=1) < voltage.min(axis=1)
    apart |= current.min(axis=1) > voltage.max(axis=1)
    wrong = table.loc[apart, "resistance"].abs()
    print(f"Hartousov: {len(wrong)} values without power of ten,")
    print(f"  all between {wrong.min():.2f} and {wrong.max():.2f}")
    line = line.select(~apart.to_numpy())
    flat = pd.DataFrame({"x": line.electrodes["x"], "elevation": 0.0})
    return line, line.with_topography(flat)


def invert(survey):
    """Invert a line, and print its misfit and its time."""
    start = time.perf_counter()
    ert = wx.ERT(**SETTINGS).fit(survey)
    spent = time.perf_counter() - start
    print(f"  {survey}")
    print(f"  misfit {ert.misfit_:.1f} %, {spent:.0f} s")
    return ert


def seen(ert):
    """The blocks that the measurements see."""
    table = ert.section_
    return table[table["coverage"] > 0.02]


def compare(line, ert):
    """Give the same line to pyGIMLi."""
    import pygimli as pg
    from pygimli.physics import ert as other

    data = pg.DataContainerERT()
    for point in line.electrodes.to_numpy(dtype=float):
        data.createSensor(list(point))
    data.resize(len(line))
    for name in "abmn":
        data.set(name, line.data[name].to_numpy(dtype=float))
    data.markValid(np.arange(len(line)))
    factor = np.array(
        other.createGeometricFactors(data, numerical=True)
    )
    data.set("k", factor)
    rho = line.data["resistance"].to_numpy() * factor
    data.set("rhoa", rho)
    data.set("err", np.full(len(line), 0.05))
    data.remove(pg.Vector(rho) <= 0)
    manager = other.ERTManager(data)
    manager.invert(lam=20, zWeight=0.3, verbose=False)
    print(f"  pyGIMLi: misfit {manager.inv.relrms():.1f} %")
    domain = manager.paraDomain
    place = np.array(domain.cellCenters())[:, :2]
    model = np.log(np.array(manager.model))
    table = seen(ert)
    near = cKDTree(place).query(
        table[["x", "elevation"]].to_numpy(), k=4
    )[1]
    theirs = model[near].mean(axis=1)
    ours = np.log(table["resistivity"].to_numpy())
    apart = np.exp(np.median(np.abs(theirs - ours)))
    print(f"  correlation {np.corrcoef(theirs, ours)[0, 1]:.2f}")
    print(f"  usual difference {100 * (apart - 1):.0f} %")


def draw(sections, name, levels):
    """One section under the other."""
    figure, axes = plt.subplots(
        len(sections),
        1,
        figsize=(11, 4.4 * len(sections)),
        layout="constrained",
        squeeze=False,
    )
    for ax, (title, ert) in zip(
        axes[:, 0], sections.items(), strict=True
    ):
        ert.plot(ax=ax, levels=levels, title=title)
    dress(figure)
    file = IMAGES / "user_guide" / f"{name}.png"
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def study(name, line, flat):
    """Invert one line with its topography, and without it."""
    ert, dry = invert(line), invert(flat)
    ours, theirs = seen(ert), seen(dry)
    both = ours.index.intersection(theirs.index)
    ratio = theirs.loc[both, "resistivity"]
    ratio = np.log(ratio / ours.loc[both, "resistivity"]).abs()
    usual, large = 100 * np.expm1(ratio.quantile([0.5, 0.95]))
    print(f"  without the topography: {usual:.0f} %")
    print(f"  usual, {large:.0f} % for 1 in 20")
    zone = pd.cut(ours["x"], 6)
    deep = pd.cut(ours["depth"], [0, 8, 15, 30, 50, 90, 150])
    middle = ours.groupby([deep, zone], observed=True)["resistivity"]
    print(middle.median().unstack().round().to_string())
    compare(line, ert)
    return {"With its topography": ert, "Taken as flat ground": dry}


def main(folder, only=None):
    """Print the numbers of the page, and draw its figures."""
    folder = Path(folder)
    if only != "hartousov":
        two = study("san_ramon", *read_san_ramon(folder))
        levels = [10, 14, 20, 28, 40, 56, 80, 112, 160, 224, 320]
        draw(two, "ert_real_hills", levels)
    if only != "san_ramon":
        two = study("hartousov", *read_hartousov(folder))
        levels = [10, 15, 22, 33, 50, 75, 110, 170, 250, 380, 570]
        first = dict(list(two.items())[:1])
        draw(first, "ert_real_long_line", levels)


if __name__ == "__main__":
    main(*sys.argv[1:])
