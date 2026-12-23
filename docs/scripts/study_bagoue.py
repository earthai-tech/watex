"""Choose where to drill, from the profiles of a village.

This is the complete study of the Bagoue tutorial. For your own site,
change the points below, and give your files:

    python study_bagoue.py profiles.csv soundings.csv
"""

import sys

import pandas as pd

import watex as wx

# The points to compare: name, then line and station.
POINTS = {
    "SE1": (11, 60),
    "SE2": (9, 120),
    "SE4": (10, 80),
    "Low of line 9": (9, 140),
    "Low of line 10": (10, 170),
}
MINIMUM_FLOW = 1.0  # m3/h, the need of a village
GEOLOGY = "GRANITES"
FEATURES = ["power", "magnitude", "shape", "type", "geology"]


def read_anomalies(file):
    """Describe the anomaly of each point."""
    lines = pd.read_csv(file)
    surveys = {}
    for name, (number, station) in POINTS.items():
        line = lines[lines["line"] == number]
        erp = wx.ResistivityProfiling(station=station).fit(line)
        surveys[name] = [erp]
    return wx.collect_features(surveys).assign(geology=GEOLOGY)


def read_layers(file):
    """Find four layers under each sounding."""
    names = [c for c in pd.read_csv(file) if c.startswith("SE")]
    rows = {}
    for name in names:
        ves = wx.VerticalSounding(n_layers=4, error=0.1)
        ves.fit(file, sounding=name)
        layer = ves.layers_.iloc[2]
        rows[name] = {
            "misfit (%)": ves.misfit_,
            "conductive layer (ohm.m)": layer["resistivity"],
            "thickness (m)": layer["thickness"],
            "bottom (m)": ves.depth_[2],
            "ohmic area (ohm.m2)": ves.ohmic_area_,
        }
    return pd.DataFrame(rows).T


def rank(sites):
    """Learn from the region, then rank the points."""
    study = wx.GroundwaterExploration(
        features=FEATURES, minimum_flow=MINIMUM_FLOW, random_state=0
    )
    study.fit(wx.datasets.load_bagoue())
    print(study.summary(), end="\n\n")
    return study.predict(sites)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    ranking = rank(read_anomalies(sys.argv[1]))
    print(ranking.round(2).to_string(), end="\n\n")
    print(read_layers(sys.argv[2]).round(1).to_string())
    ranking.to_csv("points_to_drill.csv")
    print("\nThe ranking is in points_to_drill.csv")
