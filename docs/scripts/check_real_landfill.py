"""Compare WaterContent with a published result on a real landfill.

The Heferlbach landfill, in Lower Austria, has three lines measured at
0.5 and 25 Hz, and seven pits that reached the bottom of the waste.
Steiner et al. (2022), https://doi.org/10.1016/j.wasman.2022.05.020,
found its water content from the seismic velocity and the resistivity
together. Their data are open, CC BY 4.0. Get and unpack
heferlbach_202010.zip from https://doi.org/10.5281/zenodo.5788393.

    python docs/scripts/check_real_landfill.py folder/data

It takes about 10 minutes, nearly all of it for the ranges.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import watex as wx
from watex.survey import ElectricalSurvey

# Place of each pit on its line and depth of the bottom of the waste
# (m), from the scripts of the authors. Then their water content, a
# fraction of the volume: the mean of their blocks (joint_inversion
# .npz, `fw`) from 1.5 m to the bottom, 1.5 m on each side.
PITS = pd.DataFrame(
    [
        (1, "A7", 25, 4.1, 0.187),
        (1, "A8", 33, 2.7, 0.093),
        (2, "A9", 57, 4.3, 0.196),
        (2, "A10", 90, 4.2, 0.192),
        (2, "A11", 101, 4.2, 0.181),
        (3, "A11", 9, 4.2, 0.230),
        (3, "A12", 16, 4.1, 0.195),
        (3, "A13", 24, 4.3, 0.174),
    ],
    columns=["line", "pit", "x", "bottom", "published"],
)
# The authors use a water of 0.2 S/m.
WATER = 5.0


def read_line(folder, line):
    """Return the survey, with x as in the figures of the authors."""
    names = [*"abmn", "resistance", "phase", "error"]
    place = folder / "01_raw" / f"P{line}" / "SIP"
    low, high = (
        pd.read_csv(
            place / f"P{line}_{name}.dat",
            sep=r"\s+",
            names=names,
            usecols=range(7),
            skiprows=1,
        ).drop_duplicates([*"abmn"])
        for name in ("500", "25000")
    )
    ground = pd.read_csv(place / "gnss_3d.csv")
    table = low.merge(high, on=[*"abmn"], suffixes=("", "_high"))
    # Part of the resistivity that is lost from 0.5 to 25 Hz.
    ratio = table["resistance_high"] / table["resistance"]
    table["chargeability"] = 1000 * (1 - ratio)
    good = (
        (table["resistance"] > 0)
        & (table["error"] < 0.05 * table["resistance"])
        & table["phase"].between(-150, 0)
        & table["chargeability"].between(-20, 300)
    )
    table = table[good].reset_index(drop=True)
    last = len(ground)
    for each in "abmn":
        # Lines 1 and 3 were measured from the other end.
        number = table[each]
        table[each] = number - 1.0 if line == 2 else last - number
    x = np.arange(last, dtype=float)
    top = pd.DataFrame(
        {
            "x": x if line == 2 else x[::-1],
            "elevation": ground.iloc[:, 3].to_numpy(),
        }
    ).sort_values("x")
    kept = [*"abmn", "resistance", "chargeability"]
    return ElectricalSurvey(table[kept], topography=top)


def compare(folder, line):
    """Return the water of the waste in each pit of one line."""
    ip = wx.IP().fit(read_line(folder, line))
    ip.explore(random_state=0)
    rows = []
    for name, ratio in {"without": None, "with": (0.05, 0.2)}.items():
        water = wx.WaterContent(
            WATER,
            temperature=(10, 20),
            polarization_ratio=ratio,
            random_state=0,
        ).fit(ip)
        for pit in PITS[PITS["line"] == line].itertuples():
            zone = water.zone(
                x=(pit.x - 1.5, pit.x + 1.5), depth=(1.5, pit.bottom)
            )
            ends = zone.loc["mean"].to_dict()
            rows.append(
                {
                    "line": line,
                    "pit": pit.pit,
                    "polarization": name,
                    "published": pit.published,
                    **ends,
                    "misfit": ip.misfit_,
                }
            )
    return rows


def main():
    folder = Path(sys.argv[1])
    with ProcessPoolExecutor(3) as pool:
        lines = pool.map(compare, [folder] * 3, (1, 2, 3))
        table = pd.DataFrame([row for part in lines for row in part])
    table["inside"] = table["published"].between(
        table["low"], table["high"]
    )
    print(table.round(2).to_string(index=False))
    error = (table["median"] - table["published"]).abs()
    by = table["polarization"]
    print(error.groupby(by).median().round(3))
    print(table["inside"].groupby(by).sum())


if __name__ == "__main__":
    main()
