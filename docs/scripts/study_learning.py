"""Compare models for the flow of boreholes, in new areas.

Usage:
    python study_learning.py [table] [--flow flow] [--block 10000]
        [--features power magnitude ...]

The table has one row for each borehole, with its features, its
flow, and the columns easting and northing (m). The results go to a
new folder, "learning_results". Without a file, Bagoue is used.
"""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import cross_val_predict

import watex as wx

MODELS = ("random_forest", "svm", "logistic")


def main():
    """Score the models, then the features of the best one."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", nargs="?")
    parser.add_argument("--flow", default="flow")
    parser.add_argument("--block", type=float, default=10_000)
    parser.add_argument("--features", nargs="+")
    given = parser.parse_args()
    results = Path("learning_results")
    results.mkdir(exist_ok=True)
    if given.table is None:
        table = wx.datasets.load_bagoue()
        table = table[table["flow"] > 0].drop(columns="sfi")
    else:
        table = pd.read_csv(given.table)
    known = wx.flow_classes(table.pop(given.flow))
    places = table[["easting", "northing"]]

    def score(name, features):
        """The score at random sites and in new areas."""
        model = wx.GroundwaterClassifier(name, features=features)
        scores = wx.validate_spatially(
            model,
            table,
            known,
            places=places,
            block_size=given.block,
        )
        return scores["score"]

    scores = {name: score(name, given.features) for name in MODELS}
    scores = pd.DataFrame(scores).T
    print(scores.round(2))
    scores.to_csv(results / "models.csv")
    best = scores["new areas"].idxmax()

    model = wx.GroundwaterClassifier(best, features=given.features)
    model.fit(table, known)
    for note in model.fit_log_:
        print("-", note)
    names = list(model.features_)
    without = {
        name: score(best, [n for n in names if n != name])
        for name in names
    }
    without = pd.DataFrame(without).T["new areas"]
    print(f"{best}, without each feature:")
    print(without.round(2))
    without.to_csv(results / "without_each_feature.csv")

    seen = cross_val_predict(
        wx.GroundwaterClassifier(best, features=given.features),
        table,
        known,
        cv=wx.SpatialBlockKFold(block_size=given.block),
        groups=places,
    )
    classes = pd.crosstab(
        pd.Series(known, name="real"),
        pd.Series(seen, name="predicted"),
    )
    print(classes)
    classes.to_csv(results / "classes.csv")


if __name__ == "__main__":
    main()
