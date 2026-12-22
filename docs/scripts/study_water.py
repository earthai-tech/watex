"""Check the water analyses of a laboratory.

Usage:
    python study_water.py [file] [--unit mg/L] [--scale village]
        [--limit fluoride=1.0 ...]

The file has one row for each sample. The results go to a new
folder, "water_results". Without a file, four invented samples are
used.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import watex as wx


def example():
    """Four samples with values usual in fractured rock."""
    return pd.DataFrame(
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
            "F": [0.4, 0.3, 2.6, 1.2],
        }
    )


def main():
    """Check, compare, and propose treatments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?")
    parser.add_argument("--unit", default="mg/L")
    parser.add_argument("--scale", default="village")
    parser.add_argument("--limit", action="append", default=[])
    given = parser.parse_args()
    results = Path("water_results")
    results.mkdir(exist_ok=True)
    pairs = [one.split("=") for one in given.limit]
    limits = {name: float(value) for name, value in pairs}

    water = wx.WaterQuality(unit=given.unit, limits=limits)
    water.fit(example() if given.file is None else given.file)
    print("Read these notes first:")
    for note in water.fit_log_:
        print("-", note)

    table = water.to_frame()
    plan = water.treatment(given.scale)
    for name, frame in {
        "samples": table,
        "above_a_limit": water.exceedances_,
        "treatments": plan,
    }.items():
        frame.to_csv(results / f"{name}.csv", index=False)
    water.irrigation_.to_csv(results / "irrigation.csv")

    passed = water.exceedances_
    for site, status in zip(water.site_, water.status_, strict=True):
        names = passed.loc[passed["site"] == site, "substance"]
        print(f"{site}: {status} ({', '.join(names) or '-'})")
    for kind in ("piper", "limits"):
        ax = water.plot(kind)
        ax.figure.savefig(results / f"{kind}.png", dpi=200)
        plt.close(ax.figure)


if __name__ == "__main__":
    main()
