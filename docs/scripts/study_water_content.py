"""Find the water content of a waste, from one line of ERT or IP.

Usage:
    python study_water_content.py [file]
        [--water-resistivity 0.4,0.7] [--temperature 15,45]
        [--samples file]

The file is one that WATex reads, or a table. The samples are a table
with x, depth, water_content (a fraction of the volume), and site for
the name of the borehole. Without a file, a simulated waste is used.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

import watex as wx


def simulate_line():
    """Waste with a wet base, and a wet place above it."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=36, spacing=5)
    mesh = wx.Mesh2D.from_survey(plan)
    content = mesh.fill(0.22)
    content[mesh.box(depth=(12, 100))] = 0.48
    content[mesh.box(x=(50, 80), depth=(4, 9))] = 0.40
    ground = wx.Ground2D(mesh, 1.5 * 0.5 * content**-2.1)
    return ground.simulate(plan, random_state=0)


def ends(text):
    """Read "0.4,0.7" or "0.5"."""
    values = tuple(float(part) for part in text.split(","))
    return values if len(values) > 1 else values[0]


def main():
    """Invert the line, find the water, and write the results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?")
    parser.add_argument("--water-resistivity", type=ends)
    parser.add_argument("--temperature", type=ends, default=25.0)
    parser.add_argument("--samples")
    given = parser.parse_args()
    if given.file and given.water_resistivity is None:
        parser.error("give the --water-resistivity of your leachate")
    results = Path("water_content_results")
    results.mkdir(exist_ok=True)

    ert = wx.ERT().fit(given.file or simulate_line())
    print(f"Misfit of the section: {ert.misfit_:.1f} %")
    ert.explore(40, random_state=0)
    model = wx.WaterContent(
        given.water_resistivity or (0.4, 0.7),
        temperature=given.temperature,
        random_state=0,
    ).fit(ert, samples=given.samples)
    print(model.summary())
    print(model.zone().round(3).to_string())
    print(model.law_.round(2).to_string())
    if given.samples and model.samples_["site"].nunique() > 1:
        print(model.check_samples().round(2).to_string())
    model.table_.to_csv(results / "blocks.csv", index=False)
    figure = model.plot("all")
    figure.savefig(results / "water_content.png", dpi=200)
    plt.close(figure)


if __name__ == "__main__":
    main()
