"""Find the polarization spectra under a line.

Usage:
    python study_sip.py [0.1=a.dat 1=b.dat ...] [--at x,depth ...]

Give one file for each frequency (Hz), four or more. The results go
to a new folder, "sip_results". Without files, a simulated line is
used, with a slow zone at 35 m and a fast zone at 80 m.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

import watex as wx


def simulate_line():
    """Two zones that differ only by their relaxation time."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=24, spacing=5)
    mesh = wx.Mesh2D.from_survey(plan)
    left = mesh.box(x=(25, 45), depth=(3, 12))
    right = mesh.box(x=(70, 90), depth=(3, 12))
    m, time = mesh.fill(0.02), mesh.fill(0.1)
    m[left | right] = 0.25
    time[left], time[right] = 1, 0.03
    ground = wx.SpectralGround2D(mesh, 100, m, time)
    frequencies = [0.05, 0.15, 0.5, 1.5, 5, 15, 50, 100]
    return ground.simulate(plan, frequencies, random_state=0)


def read_place(text):
    """Turn "35,7" into a distance and a depth."""
    x, depth = text.split(",")
    return float(x), float(depth)


def main():
    """Fit, draw and write the spectra."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*")
    parser.add_argument("--at", type=read_place, action="append")
    given = parser.parse_args()
    results = Path("sip_results")
    results.mkdir(exist_ok=True)
    if given.files:
        pairs = [one.split("=", 1) for one in given.files]
        line = {float(hertz): name for hertz, name in pairs}
    else:
        line = simulate_line()

    sip = wx.SIP().fit(line)
    print(sip.summary())
    for name, views in {
        "all": "all",
        "times": ["section", "phase", "relaxation_time"],
        "check": ["misfit", "coverage"],
    }.items():
        figure = sip.plot(views)
        figure.savefig(results / f"{name}.png", dpi=200)
        plt.close(figure)
    sip.section_.to_csv(results / "section.csv", index=False)

    for x, depth in given.at or [(35, 7), (80, 7)]:
        name = f"spectrum_{x:g}m_{depth:g}m"
        sip.spectrum(x, depth).to_csv(
            results / f"{name}.csv", index=False
        )
        ax = sip.plot_spectrum(x, depth)
        ax.figure.savefig(results / f"{name}.png", dpi=200)
        plt.close(ax.figure)


if __name__ == "__main__":
    main()
