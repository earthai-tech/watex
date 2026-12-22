"""Find the sections of a spread-spectrum line from its recordings.

Usage:
    python study_ssip.py folder [--topography file] [--b position]

The folder has the .SRS files of one line. The results go to a new
folder, "ssip_results": the sections with and without the
correction of the cables, a short and a long measurement, and the
tables of the measurements and of the section.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

import watex as wx


def save(figure, name):
    """Write a figure in the folder of the results."""
    figure.savefig(Path("ssip_results") / name, dpi=200)
    plt.close(figure)


def main():
    """Read, fit twice, and draw."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    parser.add_argument("--topography")
    parser.add_argument("--b", type=float)
    given = parser.parse_args()
    results = Path("ssip_results")
    results.mkdir(exist_ok=True)

    survey = wx.read_srs(
        f"{given.folder}/*.SRS", b=given.b, topography=given.topography
    )
    print(survey)
    clean = wx.SSIP().fit(survey)
    raw = wx.SSIP(remove_coupling=False).fit(survey)
    print(clean.summary())

    save(clean.plot(["section", "phase", "normalized"]), "clean.png")
    save(raw.plot(["section", "phase"]), "with_the_cables.png")
    save(clean.plot(["misfit", "coverage"]), "check.png")

    table = clean.processor_.table_
    away = (table[["m", "n"]].mean(axis=1) - table["a"]).abs()
    for name, row in {
        "short": away.idxmin(),
        "long": away.idxmax(),
    }.items():
        ax = clean.plot_signal(table["a"][row], table["m"][row])
        save(ax.figure, f"{name}_measurement.png")
    table.to_csv(results / "measurements.csv", index=False)
    clean.section_.to_csv(results / "section.csv", index=False)


if __name__ == "__main__":
    main()
