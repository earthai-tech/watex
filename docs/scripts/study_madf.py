"""Find the unusual zones of your resistivity lines with MADF.

Usage:
    python study_madf.py [files] [--reference file] [--target low]

A file is a Res2dinv file, a .WDA file or a table. The results go to
a new folder, "madf_results". With a reference, a line on clean
ground, the others are compared with it. Without files, a simulated
landfill with a leak from 105 to 150 m is used.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import watex as wx


def simulate_line():
    """Waste on a membrane, with leachate under it."""
    plan = wx.make_survey(
        "wenner", n_electrodes=48, spacing=5, dipoles=range(1, 15)
    )
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(300)
    rho[mesh.box(depth=(0, 12))] = 30
    rho[mesh.box(depth=(12, 13.5))] = 3000
    rho[mesh.box(x=(105, 150), depth=(13.5, 28))] = 8
    return wx.Ground2D(mesh, rho).simulate(plan, random_state=1)


def main():
    """Fit each line, and write its zones and its figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*")
    parser.add_argument("--reference")
    parser.add_argument(
        "--target", choices=["both", "low", "high"], default="low"
    )
    given = parser.parse_args()
    lines = {Path(f).stem: f for f in given.files}
    if not lines:
        lines = {"landfill": simulate_line()}
    results = Path("madf_results")
    results.mkdir(exist_ok=True)

    usual = None
    if given.reference:
        usual = wx.MADF(target=given.target, random_state=0)
        usual.fit(wx.ERT().fit(given.reference))
    zones = []
    for name, data in lines.items():
        ert = wx.ERT().fit(data)
        madf = wx.MADF(target=given.target, random_state=0).fit(ert)
        zones.append(madf.zones_.assign(line=name))
        figure = madf.plot("all", title=name)
        figure.savefig(results / f"{name}.png", dpi=200)
        plt.close(figure)
        madf.table_.to_csv(results / f"{name}.csv", index=False)
        if usual is not None:
            ax = usual.plot(data=ert, title=name)
            ax.figure.savefig(results / f"{name}_reference.png")
            plt.close(ax.figure)
    table = pd.concat(zones).reset_index()
    table.to_csv(results / "zones.csv", index=False)
    print(table.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
