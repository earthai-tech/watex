"""Separate clay from water on a line with induced polarization.

Usage: python study_ip.py [file] [--rho 80] [--ip 20]

The file has the resistivity, and a chargeability or a phase. A
block is conductive below --rho (ohm.m), and polarized above --ip
(mV/V or mrad). The results go to a new folder, "ip_results".
Without a file, a simulated line is used, with clay from 35 to 60 m
and salt water from 95 to 120 m.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import watex as wx


def simulate_line():
    """Two bodies with the same resistivity."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=32, spacing=5)
    mesh = wx.Mesh2D.from_survey(plan)
    clay = mesh.box(x=(35, 60), depth=(3, 14))
    salt = mesh.box(x=(95, 120), depth=(3, 14))
    rho, m = mesh.fill(200), mesh.fill(5)
    rho[clay | salt] = 30
    m[clay] = 60
    ground = wx.Ground2D(mesh, rho, chargeability=m)
    return ground.simulate(plan, random_state=0)


def main():
    """Fit, draw and name the blocks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?")
    parser.add_argument("--rho", type=float, default=80)
    parser.add_argument("--ip", type=float, default=20)
    given = parser.parse_args()
    results = Path("ip_results")
    results.mkdir(exist_ok=True)

    ip = wx.IP().fit(given.file or simulate_line())
    print(ip.summary())
    for name, views in {
        "polarization": "all",
        "three_views": ["section", "ip", "normalized"],
        "check": ["ip_misfit", "coverage"],
    }.items():
        figure = ip.plot(views)
        figure.savefig(results / f"{name}.png", dpi=200)
        plt.close(figure)

    table = ip.section_
    low = table["resistivity"] < given.rho
    polarized = table[ip.ip_].abs() > given.ip
    table["ground"] = np.select(
        [low & polarized, low],
        ["clay is likely", "water is possible"],
        "resistive",
    )
    table.to_csv(results / "section.csv", index=False)
    seen = table[table["coverage"] > 0.02]
    groups = seen.groupby("ground")
    print(groups[["resistivity", ip.ip_]].median().round(1))
    print(groups[["x", "depth"]].agg(["min", "max"]).round(0))


if __name__ == "__main__":
    main()
