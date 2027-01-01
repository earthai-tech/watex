"""Check the sensors of your plant, learn its dose, and review it.

Usage:
    python study_treatment.py [records.csv jar_tests.csv]
        [--samples samples.csv] [--goal 5] [--ahead 4h]

The records have one row for each hour or day, with a date and the raw
turbidity, and if you have them the pH, the alkalinity, the dose, the
flow and the rain. The jar tests have one row for each jar. The
results go to a new folder, "treatment_results". Without files, an
invented plant is used.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

import watex as wx
from watex.exceptions import WatexError


def save(ax, path):
    """Write a figure in a file."""
    ax.figure.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(ax.figure)


def main():
    """Do each step that the files allow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="?")
    parser.add_argument("jars", nargs="?")
    parser.add_argument("--samples")
    parser.add_argument("--goal", type=float, default=5)
    parser.add_argument("--ahead", default="4h")
    given = parser.parse_args()
    if given.records and not given.jars:
        parser.error("give the jar tests too")
    records, jars, samples = given.records, given.jars, given.samples
    if records is None:
        records, jars, samples, _ = wx.simulate_plant()
    results = Path("treatment_results")
    results.mkdir(exist_ok=True)

    check = wx.SensorCheck().fit(records, samples=samples)
    print(check.problems_.to_string(index=False))
    print(*check.fit_log_, sep="\n")
    check.clean_.to_csv(results / "clean.csv", index=False)
    save(check.plot(), results / "sensor.png")

    tests = wx.JarTest(goal=given.goal).fit(jars)
    print(*tests.fit_log_, sep="\n")
    tests.to_frame().to_csv(results / "jar_tests.csv", index=False)
    save(tests.plot(), results / "jar_tests.png")

    # Only the quantities that both files have can give a dose.
    known = [
        n
        for n in ("ph", "conductivity", "temperature", "alkalinity")
        if n in check.clean_ and n in tests.to_frame()
    ]
    try:
        advisor = wx.DoseAdvisor(features=known).fit(tests)
        print(advisor.comparison_.round(2).to_string())
        print(*advisor.fit_log_, sep="\n")
        advice = advisor.advise(check.clean_)
        advice.to_csv(results / "advice.csv", index=False)
        save(advisor.plot(), results / "advice.png")
    except WatexError as error:
        print(f"No advice: {error}")

    try:
        storm = wx.TurbidityForecast(given.ahead).fit(check.clean_)
        print(storm.comparison_.round(2).to_string())
        print(*storm.fit_log_, sep="\n")
        save(storm.plot(), results / "flood.png")
    except WatexError as error:
        print(f"No forecast: {error}")


if __name__ == "__main__":
    main()
