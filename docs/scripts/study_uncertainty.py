"""Give the interval and the chance of each new site.

Usage:
    python study_uncertainty.py [boreholes sites] [--minimum 1]
        [--coverage 0.9] [--block 20000] [--flow flow]

Both tables have the same features, with easting and northing (m).
The first one also has the flow. The results go to a new folder,
"uncertainty_results". Without files, Bagoue is cut in two.
"""

import argparse
from pathlib import Path

import pandas as pd

import watex as wx
from watex.uncertainty import ConformalRegressor, check_coverage


def main():
    """Fit, check the promise, and predict."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*")
    parser.add_argument("--flow", default="flow")
    parser.add_argument("--minimum", type=float, default=1)
    parser.add_argument("--coverage", type=float, default=0.9)
    parser.add_argument("--block", type=float, default=20_000)
    given = parser.parse_args()
    results = Path("uncertainty_results")
    results.mkdir(exist_ok=True)
    if given.files:
        known, new = (pd.read_csv(file) for file in given.files)
    else:
        table = wx.datasets.load_bagoue().drop(columns="sfi")
        known = table.sample(380, random_state=0)
        new = table.drop(known.index).drop(columns="flow")
    flow = known.pop(given.flow)
    places = known[["easting", "northing"]]

    areas = wx.SpatialBlockKFold(block_size=given.block)
    model = ConformalRegressor(
        wx.GroundwaterRegressor(random_state=0),
        coverage=given.coverage,
        cv=areas,
    )
    real = check_coverage(model, known, flow, cv=areas, groups=places)
    print(f"Asked: {given.coverage}. Found in new areas:")
    print(real.round(2))
    real.to_csv(results / "real_coverage.csv")

    model.fit(known, flow, groups=places)
    sites = model.predict_interval(new)
    sites["chance"] = model.predict_chance(new, given.minimum)
    sites = new.join(sites).sort_values("chance", ascending=False)
    sites.to_csv(results / "sites.csv", index=False)
    columns = ["prediction", "low", "high", "chance"]
    print(sites[columns].head(10).round(2))


if __name__ == "__main__":
    main()
