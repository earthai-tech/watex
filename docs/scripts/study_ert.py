"""Find the section under a line, and the best place to drill.

Usage:
    python study_ert.py [file] [--topography file] [--below 100]

The file is a Res2dinv file, a .WDA file or a table. The results
go to a new folder, "ert_results". Without a file, a simulated line
with a fractured zone from 70 to 85 m is used.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

import watex as wx


def simulate_line():
    """A soil, a rock, and a fractured zone."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=32, spacing=5)
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(600)
    rho[mesh.box(depth=(0, 4))] = 120
    rho[mesh.box(x=(70, 85), depth=(4, 40))] = 60
    return wx.Ground2D(mesh, rho).simulate(plan, random_state=0)


def main():
    """Fit, check, draw and choose."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?")
    parser.add_argument("--topography")
    parser.add_argument("--below", type=float, default=100)
    parser.add_argument(
        "--depth", type=float, nargs=2, default=(6, 16)
    )
    given = parser.parse_args()
    if given.file:
        line = wx.read_ert(given.file, topography=given.topography)
    else:
        line = simulate_line()
    results = Path("ert_results")
    results.mkdir(exist_ok=True)

    ert = wx.ERT().fit(line)
    print(ert.summary())
    for name, views in {
        "all": "all",
        "check": ["misfit", "coverage"],
    }.items():
        figure = ert.plot(views)
        figure.savefig(results / f"{name}.png", dpi=200)
        plt.close(figure)

    print("Finding other sections. A long line can take an hour.")
    ert.explore(random_state=0)
    figure = ert.plot(["low", "high"])
    figure.savefig(results / "intervals.png", dpi=200)
    table = ert.section_
    table["chance"] = ert.chance(below=given.below)
    table.to_csv(results / "section.csv", index=False)

    part = table[table["depth"].between(*given.depth)]
    along = part.groupby("x")["chance"].mean()
    print(
        f"Best place: {along.idxmax():.0f} m, with a chance of "
        f"{along.max():.0%} to be below {given.below:g} ohm.m."
    )


if __name__ == "__main__":
    main()
