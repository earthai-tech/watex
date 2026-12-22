"""Turn a folder of field files into one table.

Usage:
    python study_campaign.py [folder] [--times 2]

The files are named site_method.csv, such as V1_erp.csv and
V1_ves.csv. A spike of a profile is a value above --times the mean
of its neighbours. The results go to a new folder,
"campaign_results". Without a folder, three sites of Gbalo are used.
"""

import argparse
from functools import partial
from pathlib import Path

import watex as wx


def remove_spikes(profile, times=2):
    """Replace a spike by the mean of its neighbours."""
    rho = profile["resistivity"]
    near = (rho.shift(1) + rho.shift(-1)) / 2
    profile["resistivity"] = rho.where(~(rho > times * near), near)
    return profile


def write_example(folder):
    """Write a profile and a sounding for three sites."""
    folder.mkdir(exist_ok=True)
    load = wx.datasets.load_gbalo
    for number in (1, 2, 3):
        profile = load(line=number)
        sounding = load("ves", sounding=f"SE{number}")
        profile.to_csv(folder / f"V{number}_erp.csv", index=False)
        sounding.to_csv(folder / f"V{number}_ves.csv", index=False)


def main():
    """Read, measure twice, and compare."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path)
    parser.add_argument("--times", type=float, default=2)
    given = parser.parse_args()
    results = Path("campaign_results")
    results.mkdir(exist_ok=True)
    if given.folder is None:
        given.folder = results / "example"
        write_example(given.folder)

    files = {}
    for file in sorted(given.folder.glob("*_*.csv")):
        site, method = file.stem.rsplit("_", 1)
        files.setdefault(site, {})[method] = file
    methods = {name: name for one in files.values() for name in one}
    raw = wx.SurveyFeatures(methods, on_error="skip")
    raw = raw.fit_transform(files)

    if "erp" in methods:
        step = partial(remove_spikes, times=given.times)
        pipeline = wx.SurveyPipeline([("spikes", step), "erp"])
        methods["erp"] = pipeline
    clean = wx.SurveyFeatures(methods, on_error="skip")
    clean = clean.fit_transform(files)

    raw.to_csv(results / "raw.csv")
    clean.to_csv(results / "clean.csv")
    print(clean.round(2).to_string())
    if "magnitude" in raw:
        change = clean["magnitude"] - raw["magnitude"]
        print("Change of the magnitude after the correction (ohm.m):")
        print(change.round(0).to_string())


if __name__ == "__main__":
    main()
