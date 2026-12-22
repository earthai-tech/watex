"""Find the hydraulic conductivity between boreholes of a line.

Usage:
    python study_hydraulic_section.py [line tests]
        [--ip] [--water-table 2] [--error 0.05]

The line is a file that watex.ERT reads, or watex.IP with --ip. The
tests need the columns pump_x, pump_depth, x, depth, flow and
drawdown. The results go to a new folder, "hydraulic_results".
Without files, a simulated sand layer cut by clay is used.
"""

import argparse
from pathlib import Path

import numpy as np

import watex as wx


def simulate():
    """A sand layer cut by clay, its line and its tests."""
    plan = wx.make_survey(
        "dipole_dipole", n_electrodes=25, spacing=2.5
    )
    mesh = wx.Mesh2D.from_survey(plan)
    k = mesh.fill(3e-5)
    k[mesh.box(depth=(3, 9))] = 3e-4
    k[mesh.box(x=(30, 60), depth=(3, 9))] = 5e-5
    k[mesh.box(depth=(9, np.inf))] = 1e-5
    ground = wx.Ground2D(mesh, 100 * (k / 1e-4) ** 0.4)
    places = [
        (x, depth)
        for x in (17.5, 30, 42.5)
        for depth in (2.5, 5, 7.5, 10, 12.5)
    ]
    return (
        ground.simulate(plan, random_state=0),
        wx.simulate_flow_tests(mesh, k, places, random_state=0),
    )


def main():
    """Fit both sections, draw and write."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*")
    parser.add_argument("--ip", action="store_true")
    parser.add_argument("--water-table", type=float, default=0)
    parser.add_argument("--error", type=float, default=0.05)
    given = parser.parse_args()
    results = Path("hydraulic_results")
    results.mkdir(exist_ok=True)
    line, tests = given.files or simulate()

    guide = (wx.IP() if given.ip else wx.ERT()).fit(line)
    water = wx.HydraulicSection(error=given.error).fit(
        tests, guide=guide, water_table=given.water_table
    )
    print(water.summary())
    ax = water.plot()
    ax.figure.savefig(results / "section.png", dpi=200)
    water.section_.to_csv(results / "section.csv", index=False)
    table = water.data_
    table["ratio"] = table["predicted"] / table["drawdown"]
    table = table.sort_values("ratio")
    table.to_csv(results / "drawdowns.csv", index=False)


if __name__ == "__main__":
    main()
