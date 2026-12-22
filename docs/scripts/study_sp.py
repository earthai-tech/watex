"""Find where water moves under a self-potential profile.

Usage:
    python study_sp.py [profile] [--ert line.dat]
        [--resistivity 100] [--error 2]

The profile needs the station (m) and the potential (mV). The
results go to a new folder, "sp_results". Without a file, a
simulated profile with two sources is used.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import watex as wx


def simulate():
    """A sphere at 90 m and a channel at 210 m."""
    x = np.arange(0, 301, 5.0)
    total = -60 * (1 + ((x - 90) / 15) ** 2) ** -1.5 + 0.03 * x
    total -= 35 * 20**2 / ((x - 210) ** 2 + 20**2)
    total += np.random.default_rng(1).normal(0, 1.5, x.size)
    return pd.DataFrame({"station": x, "potential": total})


def main():
    """Fit the bodies, then the section."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", nargs="?")
    parser.add_argument("--ert")
    parser.add_argument("--resistivity", type=float, default=100)
    parser.add_argument("--error", type=float, default=2)
    given = parser.parse_args()
    results = Path("sp_results")
    results.mkdir(exist_ok=True)
    data = simulate() if given.profile is None else given.profile

    bodies = wx.SelfPotential().fit(data)
    print(bodies.sources_.round(1).to_string())
    for note in bodies.fit_log_:
        print("-", note)
    bodies.sources_.to_csv(results / "sources.csv", index=False)
    bodies.alternatives_.to_csv(results / "shapes.csv", index=False)
    ax = bodies.plot()
    ax.figure.savefig(results / "sources.png", dpi=200)
    plt.close(ax.figure)

    ground = given.resistivity
    if given.ert is not None:
        ground = wx.ERT().fit(given.ert)
    flow = wx.SPSection(error=given.error).fit(data, ground)
    print(flow.zones_.round(1).to_string())
    flow.zones_.to_csv(results / "zones.csv", index=False)
    ax = flow.plot()
    ax.figure.savefig(results / "section.png", dpi=200)


if __name__ == "__main__":
    main()
