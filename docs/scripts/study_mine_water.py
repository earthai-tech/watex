"""Study the water of a mine, or any difficult water, with your files.

Usage:
    python study_mine_water.py [samples.csv] [--wet-months 5 6 7]
        [--steps STEP STEP ...] [--batches batches.csv]
        [--costs costs.csv --capacity 300 --load 0.6 0.85 1]

The samples have one row for each date, with the substances in columns
such as "As (µg/L)". Without --steps, WATex proposes some treatments.
The costs have the columns name, kind, basis, amount, low, high and
life. The results go to a new folder, "mine_water_results". Without
files, an invented mine is used.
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
    parser.add_argument("samples", nargs="?")
    parser.add_argument("--wet-months", type=int, nargs="+")
    parser.add_argument("--steps", nargs="+")
    parser.add_argument("--batches")
    parser.add_argument("--costs")
    parser.add_argument("--capacity", type=float)
    parser.add_argument("--load", type=float, nargs=3)
    given = parser.parse_args()
    if given.costs and not given.capacity:
        parser.error("--costs needs --capacity")
    samples, batches = given.samples, given.batches
    if samples is None:
        samples, _, batches, _ = wx.simulate_mine_water()
        given.wet_months = [5, 6, 7, 10, 11]
    results = Path("mine_water_results")
    results.mkdir(exist_ok=True)

    source = wx.WaterSource(wet_months=given.wet_months).fit(samples)
    print(source.summary())
    source.to_frame().to_csv(results / "to_plan_for.csv", index=False)
    save(source.plot(), results / "to_plan_for.png")
    uses = wx.WaterQuality().fit(samples).uses()
    uses.to_csv(results / "uses.csv", index=False)

    try:
        steps = given.steps
        if steps is None:
            found = wx.TreatmentTrain.propose(source)
            print(found.to_string(index=False))
            print(*found.attrs["log"], sep="\n")
            steps = found["steps"][0].split(" + ")
        train = wx.TreatmentTrain(steps).fit(source)
        print(train.to_frame().round(4).to_string(index=False))
        print(*train.fit_log_, sep="\n")
        train.to_frame().to_csv(results / "train.csv", index=False)
        save(train.plot(), results / "train.png")
    except WatexError as error:
        print(f"No treatment: {error}")

    if batches is not None:
        gate = wx.BatchRelease().fit(batches)
        print(gate.summary())
        gate.to_frame().to_csv(results / "batches.csv", index=False)
        save(gate.plot(), results / "batches.png")

    if given.costs:
        load = given.load or 1.0
        cost = wx.ServiceCost(given.capacity, load=load)
        cost.fit(given.costs)
        print(cost.summary())
        save(cost.plot(), results / "cost.png")
        if len(cost.effects_):
            save(cost.plot_effects(), results / "effects.png")


if __name__ == "__main__":
    main()
