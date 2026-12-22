"""Check the section of a line with pyGIMLi or SimPEG.

Usage:
    python study_solvers.py [file] [--topography file]
        [--solvers pygimli simpeg]

The file is a Res2dinv file, a .WDA file or a table. The results
go to a new folder, "solver_results". Without a file, a simulated
line with a fractured zone from 70 to 85 m is used. Install the
solvers with: pip install "watex[pygimli,simpeg]"
"""

import argparse
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import watex as wx


def simulate_line():
    """A soil, a rock, and a fractured zone."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=32, spacing=5)
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(600)
    rho[mesh.box(depth=(0, 4))] = 120
    rho[mesh.box(x=(70, 85), depth=(4, 40))] = 60
    return wx.Ground2D(mesh, rho).simulate(plan, random_state=0)


def fit_all(line, names):
    """Invert the line with each solver, and measure the time."""
    found, rows = {}, []
    for name in names:
        start = perf_counter()
        ert = wx.ERT(solver=name).fit(line)
        rows.append(
            {
                "solver": name,
                "time_s": round(perf_counter() - start, 1),
                "misfit": round(ert.misfit_, 2),
                "iterations": ert.n_iter_,
            }
        )
        found[name] = ert
    return found, pd.DataFrame(rows).set_index("solver")


def compare(found):
    """Return the blocks, with the difference of each solver (%)."""
    usual = found["watex"].section_
    table = usual[["x", "depth", "resistivity", "coverage"]].copy()
    for name, ert in found.items():
        if name != "watex":
            ratio = ert.section_["resistivity"] / usual["resistivity"]
            table[name] = 100 * (ratio - 1)
    return table


def main():
    """Fit, compare, draw and save."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?")
    parser.add_argument("--topography")
    parser.add_argument(
        "--solvers",
        nargs="+",
        choices=["pygimli", "simpeg"],
        default=["pygimli"],
    )
    given = parser.parse_args()
    if given.file:
        line = wx.read_ert(given.file, topography=given.topography)
    else:
        line = simulate_line()
    results = Path("solver_results")
    results.mkdir(exist_ok=True)

    found, summary = fit_all(line, ["watex", *given.solvers])
    table = compare(found)
    seen = table["coverage"] > 0.05
    for name in given.solvers:
        apart = table.loc[seen, name].abs()
        summary.loc[name, "usual_difference"] = round(
            apart.median(), 1
        )
        summary.loc[name, "largest_difference"] = round(apart.max(), 1)
        worst = table.loc[apart.idxmax()]
        print(
            f"{name}: largest difference at {worst['x']:.0f} m, "
            f"{worst['depth']:.0f} m deep."
        )
    print(summary.to_string())
    summary.to_csv(results / "summary.csv")
    table.to_csv(results / "differences.csv", index=False)

    # The same colors, so that the sections can be compared.
    low, high = np.log10(table["resistivity"].quantile([0.02, 0.98]))
    levels = np.logspace(low, high, 9)
    figure, axes = plt.subplots(
        len(found),
        1,
        figsize=(9, 3 * len(found)),
        layout="constrained",
    )
    for ax, (name, ert) in zip(axes, found.items(), strict=True):
        ert.plot(ax=ax, levels=levels, title=name)
    figure.savefig(results / "sections.png", dpi=200)
    plt.close(figure)


if __name__ == "__main__":
    main()
