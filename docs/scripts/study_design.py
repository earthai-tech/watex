"""Choose the array and the spacing before the field work.

Usage:
    python study_design.py [--width 10] [--top 3] [--bottom 40]
        [--target 60] [--rock 800] [--length 155] [--noise 0.03]

A target is put in the middle of the line, and three arrays are
tried with three spacings. The results go to a new folder,
"design_results".
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import watex as wx


def main():
    """Simulate, invert and compare."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name, value in {
        "width": 10,
        "top": 3,
        "bottom": 40,
        "target": 60,
        "rock": 800,
        "length": 155,
        "noise": 0.03,
    }.items():
        parser.add_argument(f"--{name}", type=float, default=value)
    given = parser.parse_args()
    results = Path("design_results")
    results.mkdir(exist_ok=True)
    middle = given.length / 2
    sides = middle - given.width / 2, middle + given.width / 2

    rows = []
    for array in ("wenner", "schlumberger", "dipole_dipole"):
        for spacing in (given.width / 2, given.width):
            count = int(given.length // spacing) + 1
            lengths = (1, 2, 3)
            if array == "wenner":
                lengths = range(1, (count - 1) // 3 + 1)
            plan = wx.make_survey(
                array,
                n_electrodes=count,
                spacing=spacing,
                dipoles=lengths,
            )
            mesh = wx.Mesh2D.from_survey(plan)
            rho = mesh.fill(given.rock)
            box = mesh.box(x=sides, depth=(given.top, given.bottom))
            rho[box] = given.target
            line = wx.Ground2D(mesh, rho).simulate(
                plan, noise=given.noise, random_state=0
            )
            ert = wx.ERT().fit(line)
            section = ert.section_
            zone = section["x"].between(*sides)
            zone &= section["depth"].between(
                given.top, given.top + given.width
            )
            table = line.to_frame()
            rows.append(
                {
                    "array": array,
                    "spacing": spacing,
                    "measurements": len(table),
                    "weakest_mohm": 1000
                    * table["resistance"].abs().min(),
                    "found": section[zone]["resistivity"].median(),
                }
            )
            ax = ert.plot("section")
            name = f"{array}_{spacing:g}m.png"
            ax.figure.savefig(results / name, dpi=200)
            plt.close(ax.figure)
    rows = pd.DataFrame(rows)
    rows.to_csv(results / "arrays.csv", index=False)
    print(f"The target has {given.target:g} ohm.m.")
    print(rows.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
