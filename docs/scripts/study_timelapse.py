"""Follow a line of electrodes from one date to the next.

Usage:
    python study_timelapse.py [March=a.dat May=b.dat ...]
        [--zone x1,x2,depth1,depth2 ...] [--change-error 0.01]
        [--topography file]

The files are given in the order of time. The results go to a new
folder, "timelapse_results". Without files, a simulated line under
which water enters is used.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import watex as wx


def simulate():
    """Water that enters the ground between 60 and 80 m."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=32, spacing=5)
    mesh = wx.Mesh2D.from_survey(plan)
    lines = {}
    bottoms = {"March": 0, "May": 6, "July": 12}
    for seed, (date, bottom) in enumerate(bottoms.items()):
        ground = mesh.fill(300)
        ground[mesh.box(depth=(0, 3))] = 100
        ground[mesh.box(x=(60, 80), depth=(0, bottom))] *= 0.6
        lines[date] = wx.Ground2D(mesh, ground).simulate(
            plan, noise=0.007, random_state=seed
        )
    return lines


def main():
    """Fit, draw and follow the zones."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*")
    parser.add_argument("--zone", action="append", default=[])
    parser.add_argument("--change-error", type=float, default=0.01)
    parser.add_argument("--topography")
    given = parser.parse_args()
    results = Path("timelapse_results")
    results.mkdir(exist_ok=True)
    lines = dict(one.split("=", 1) for one in given.files)

    lapse = wx.TimeLapse(change_error=given.change_error)
    lapse.fit(lines or simulate(), topography=given.topography)
    print(lapse.summary())
    print(lapse.quality_.round(2))
    for kind in ("change", "clear", "section"):
        figure = lapse.plot(kind=kind)
        figure.savefig(results / f"{kind}.png", dpi=200)
        plt.close(figure)
    lapse.changes_.to_csv(results / "changes.csv", index=False)

    history = {}
    for text in given.zone or ["60,80,6,12"]:
        left, right, top, bottom = map(float, text.split(","))
        history[text] = lapse.zone((left, right), (top, bottom))
    history = pd.concat(history, names=["zone"])
    print(history.round(1))
    history.to_csv(results / "zones.csv")


if __name__ == "__main__":
    main()
