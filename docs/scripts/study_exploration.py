"""Rank new sites from known boreholes.

Usage:
    python study_exploration.py [boreholes sites] [--minimum 1]
        [--features power magnitude ...]

The first table has the features and the flow of known boreholes,
and the second one the features of the new sites. The results go to
a new folder, "exploration_results". Without files, 50 boreholes of
Bagoue play the part of the new sites.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import watex as wx


def main():
    """Learn, check, and rank."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*")
    parser.add_argument("--minimum", type=float, default=1)
    parser.add_argument("--features", nargs="+")
    given = parser.parse_args()
    results = Path("exploration_results")
    results.mkdir(exist_ok=True)
    if given.files:
        known, new = (pd.read_csv(file) for file in given.files)
    else:
        table = wx.datasets.load_bagoue().drop(columns="sfi")
        table = table[table["flow"] > 0]
        known = table.sample(320, random_state=0)
        new = table.drop(known.index).drop(columns="flow")

    study = wx.GroundwaterExploration(
        minimum_flow=given.minimum,
        features=given.features,
        random_state=0,
    ).fit(known)
    print(study.summary())
    ax = study.plot()
    ax.figure.savefig(results / "quality.png", dpi=200)
    plt.close(ax.figure)
    if study.score_ < 0.1:
        raise SystemExit(
            "The model is no better than the mean flow: no ranking."
        )

    sites = study.predict(new)
    sites.to_csv(results / "ranking.csv")
    ax = study.plot(sites)
    ax.figure.savefig(results / "ranking.png", dpi=200)
    print(sites.head(10).round(2))
    strange = sites[sites["caution"] != ""]
    if len(strange):
        print("Look at these surveys again:")
        print(strange["caution"])


if __name__ == "__main__":
    main()
