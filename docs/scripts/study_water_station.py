"""Study the records of a station that measures a water.

Usage:
    python study_water_station.py [records.csv] [--site S1]
        [--limits turbidity=400 ph=6,9] [--visits visits.csv]
        [--events events.csv] [--samples samples.csv]

The records have a date and one column for each probe. The visits
have the columns date, quantity, before, after, standard and reading.
The events, which really happened, have start and end. The results go
to a new folder, "water_station_results". Without files, an invented
station is used.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

import watex as wx


def save(ax, path):
    """Write a figure in a file."""
    ax.figure.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(ax.figure)


def read_limits(words):
    """Turn "ph=6,9" into the limits of WaterWatch."""
    out = {}
    for word in words or []:
        name, _, ends = word.partition("=")
        ends = tuple(float(x) for x in ends.split(","))
        out[name] = ends if len(ends) == 2 else ends[0]
    return out or None


def main():
    """Do each step that the files allow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="?")
    parser.add_argument("--site")
    parser.add_argument("--limits", nargs="+")
    parser.add_argument("--visits")
    parser.add_argument("--events")
    parser.add_argument("--samples")
    given = parser.parse_args()
    records, visits = given.records, given.visits
    events, samples = given.events, given.samples
    if records is None:
        station = wx.simulate_station()
        records, visits = station.records, station.visits
        events, samples = station.events, station.samples
        given.limits = ["turbidity=400", "ph=6,9"]
    results = Path("water_station_results")
    results.mkdir(exist_ok=True)

    table = wx.read_station(records)
    print(*table.attrs["log"], sep="\n")
    check = wx.SensorCheck().fit(table, site=given.site)
    print(check.summary())
    check.problems_.to_csv(results / "problems.csv", index=False)

    watch = wx.WaterWatch(read_limits(given.limits))
    watch.fit(table, visits=visits, site=given.site)
    print(watch.summary())
    print(*watch.messages(), sep="\n")
    watch.alerts_.to_csv(results / "alerts.csv", index=False)
    watch.write_rules(results / "rules.json")
    save(watch.plot(), results / "alerts.png")

    if events is not None:
        review = wx.AlertReview().fit(watch, events, samples=samples)
        print(review.summary())
        review.table_.to_csv(results / "events.csv", index=False)

    if visits is not None:
        probe = wx.ProbeCorrection()
        probe.fit(table, visits, site=given.site)
        print(probe.summary())
        probe.corrected_.to_csv(results / "corrected.csv", index=False)
        probe.errors_.to_csv(results / "errors.csv", index=False)
        save(probe.plot(), results / "probes.png")


if __name__ == "__main__":
    main()
