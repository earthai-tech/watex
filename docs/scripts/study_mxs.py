"""Choose the next sections to pump, from logs and a few known K.

Usage:
    python study_mxs.py [layers.csv] [--borehole H502]
        [--groups 3] [--thickness 8] [--risk 0.2]

The table has one row for each layer: borehole, depth_top,
depth_bottom, the logs, and k in m/d where it was measured. The
results go to a new folder, "mxs_results". Without a file, the
script uses the boreholes of Hongliu.
"""

import argparse
import warnings
from pathlib import Path

import pandas as pd

import watex as wx

NOT_LOGS = ["k", "aquifer_group", "depth_bottom"]


def test_deeper(logs, classes, groups):
    """Hide the deepest third of the pumped layers, and predict."""
    known = logs[classes.notna()]
    limit = known.groupby("borehole")["depth_top"].transform(
        lambda depth: depth.quantile(2 / 3)
    )
    hidden = known.index[known["depth_top"] >= limit]
    seen = classes.copy()
    seen[hidden] = None
    model = wx.MXS(n_groups=groups, random_state=0)
    model.fit(logs, seen)
    right = model.predict(logs.loc[hidden]) == classes[hidden]
    risk = pd.cut(
        model.predict_risk(logs.loc[hidden]), [-0.01, 0.2, 0.4, 1]
    )
    return right.groupby(risk, observed=False).agg(["mean", "size"])


def main():
    """Name the groups, test the model, then choose sections."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layers", nargs="?")
    parser.add_argument("--borehole", default="H502")
    parser.add_argument("--groups", type=int, default=3)
    parser.add_argument("--thickness", type=float, default=8)
    parser.add_argument("--risk", type=float, default=0.2)
    given = parser.parse_args()
    if given.layers is None:
        layers = wx.datasets.load_hongliu()
    else:
        layers = pd.read_csv(given.layers)
    here = layers["borehole"] == given.borehole
    if not here.any():
        names = ", ".join(map(str, layers["borehole"].unique()))
        parser.error(
            f"no borehole {given.borehole}; there are {names}"
        )
    results = Path("mxs_results")
    results.mkdir(exist_ok=True)

    logs = layers.drop(columns=NOT_LOGS, errors="ignore")
    classes = pd.Series(
        wx.permeability_classes(layers["k"]), layers.index
    )
    # The agreement is printed below, so its warning is not needed.
    warnings.simplefilter("ignore")
    model = wx.MXS(n_groups=given.groups, random_state=0)
    model.fit(logs, classes)
    print("Classes of K in each group:")
    print(model.similarity_.round(2))
    print(f"Agreement: {model.agreement_:.2f}")
    print("\nDeeper in a tested borehole, right classes by risk:")
    print(test_deeper(logs, classes, given.groups).round(2))
    print("\nIn a new borehole:")
    scores = wx.validate_boreholes(
        model, logs, classes, boreholes=layers["borehole"]
    )
    print(scores.round(2))

    column = layers[here].assign(
        group=model.groups_[here],
        predicted=model.predict(logs[here]),
        risk=model.predict_risk(logs[here]).round(2),
    )
    column.to_csv(results / "borehole.csv", index=False)
    height = column["depth_bottom"] - column["depth_top"]
    targets = column[
        column["k"].isna()
        & (height >= given.thickness)
        & (column["risk"] < given.risk)
    ]
    targets = targets.sort_values(
        ["predicted", "risk"], ascending=[False, True]
    )
    targets.to_csv(results / "next_sections.csv", index=False)
    print(f"\nNext sections in {given.borehole}:")
    if classes[here].isna().all():
        print("This borehole has no test. Pump one section first,")
        print("because the model is not reliable in it.")
    names = ["depth_top", "depth_bottom", "predicted", "risk"]
    if "strata" in targets:
        names.insert(2, "strata")
    print(targets[names].to_string(index=False))


if __name__ == "__main__":
    main()
