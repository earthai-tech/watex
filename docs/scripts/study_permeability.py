"""Predict the class of K in layers where it was not measured.

Usage:
    python study_permeability.py [logs] [--k k]
        [--borehole borehole] [--groups 3]

The table has one row for each layer, with its logs. K is empty
where it was not measured. The results go to a new folder,
"permeability_results". Without a file, Hongliu is used.
"""

import argparse
import warnings
from pathlib import Path

import pandas as pd

import watex as wx


def main():
    """Test in new boreholes, then predict."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="?")
    parser.add_argument("--k", default="k")
    parser.add_argument("--borehole", default="borehole")
    parser.add_argument("--groups", type=int, default=3)
    given = parser.parse_args()
    results = Path("permeability_results")
    results.mkdir(exist_ok=True)
    if given.logs is None:
        logs, k = wx.datasets.load_hongliu(return_X_y=True)
    else:
        logs = pd.read_csv(given.logs)
        k = logs.pop(given.k)
    known = wx.permeability_classes(k)

    # The agreement is printed below, so its warning is not needed.
    warnings.simplefilter("ignore")
    mixed = wx.MXS(n_groups=given.groups, random_state=0)
    scores = {
        name: wx.validate_boreholes(
            model, logs, known, boreholes=logs[given.borehole]
        )["score"]
        for name, model in {
            "MXS": mixed,
            "logistic": wx.GroundwaterClassifier("logistic"),
        }.items()
    }
    scores = pd.DataFrame(scores)
    print(scores.round(2))
    scores.to_csv(results / "scores.csv")

    mixed.fit(logs, known)
    print(f"Agreement of the groups: {mixed.agreement_:.2f}")
    print(f"Groups used: {mixed.uses_groups_}")
    mixed.similarity_.to_csv(results / "groups.csv")
    layers = logs.assign(
        measured=known,
        predicted=mixed.predict(logs),
        risk=mixed.predict_risk(logs),
    )
    layers.to_csv(results / "layers.csv", index=False)
    guess = scores.loc["simple guess", "MXS"]
    if scores.loc["new boreholes", "MXS"] < guess + 0.1:
        print("Do not use layers.csv for a new borehole: the model")
        print("is hardly better than a guess there.")


if __name__ == "__main__":
    main()
