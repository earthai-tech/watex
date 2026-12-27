"""Check the alarms of ZoneWatch on two years of real measurements.

A line stayed above the cave of Rochefort, Belgium, and measured each
day. There is no leak, but a lot of rain. So each alarm is false. Then
a leak is put in the same measurements, and it should be found.

The data are those of Watlet and others (2018), CC BY 4.0. Get
data_published.zip from https://doi.org/10.5281/zenodo.1158631 and
unpack it. The calculation takes about 6 minutes with 4 processors.

    python docs/scripts/check_zone_watch.py data_published
"""

import copy
import re
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress

import watex as wx
from watex.geophysics.ert._timelapse import _same

IMAGES = Path(__file__).parents[1] / "source" / "images"
#: One date in four. The first 77 are the first year.
EACH, YEAR = 4, 77
ZONES = {
    f"{x} m, {top} to {bottom} m": (x, x + 5, top, bottom)
    for x in range(3, 37, 5)
    for top, bottom in ((0, 1.5), (1.5, 3.5), (3.5, 6))
}
#: The leaks: 5 m wide, from 0.5 to 3 m deep.
PLACES, FALLS, STARTS = (8, 20, 30), (40, 60, 80), (85, 110, 135)


def find_files(folder):
    """Return the file of each date."""
    place = folder / "ERT monitoring/Filtered_ERT_data/Gradient"
    found = {}
    for path in place.glob("*.data"):
        day, hour = re.search(r"(\d{8})_(\d{6})", path.name).groups()
        found[f"{pd.Timestamp(f'{day} {hour}')}"] = path
    return {date: found[date] for date in sorted(found)[::EACH]}


def follow(files):
    """Return the changes since the first date."""
    warnings.simplefilter("ignore")
    return wx.TimeLapse().fit(files)


def join(parts):
    """Return one TimeLapse from several with the same first date."""
    whole = parts[0]
    for part in parts[1:]:
        for name in ("sections_", "changes_", "clear_"):
            known, more = getattr(whole, name), getattr(part, name)
            fresh = more.columns.difference(known.columns)
            setattr(whole, name, known.join(more[fresh]))
        whole.quality_ = pd.concat([whole.quality_, part.quality_])
        whole.dates_ = whole.dates_ + part.dates_[1:]
    whole.dates_ = sorted(whole.dates_)
    whole.quality_ = whole.quality_.sort_index()
    return whole


def leak(lapse, files, x, fall, start, count=2):
    """Put a leak in the measurements of ``count`` dates."""
    warnings.simplefilter("ignore")
    first, out = lapse.ert_, copy.copy(lapse)
    cell, solver = first.blocks_.cell, first._solver
    table = lapse.sections_
    inside = table["x"].between(x, x + 5)
    inside &= table["depth"].between(0.5, 3)
    later = lapse.dates_[start : start + count]
    out.dates_ = lapse.dates_[:start]
    for name in ("sections_", "changes_", "clear_"):
        setattr(out, name, getattr(lapse, name).drop(columns=later))
    out.quality_ = lapse.quality_.drop(index=later)
    for date in later:
        rho = table[date].to_numpy()
        wet = np.where(inside, rho * (1 - fall / 100), rho)
        ratio = solver.response(wet[cell]) / solver.response(rho[cell])
        survey = wx.read_ert(files[date])
        rows, there = _same(first.survey_, survey)
        value = survey.data["resistance"].to_numpy().copy()
        value[there] *= ratio[rows]
        out.add(date, survey.with_data(resistance=value))
    return out


def judge(lapse, files, x, fall, start):
    """Return whether the leak is an alarm at its second date."""
    found = leak(lapse, files, x, fall, start)
    zone = {"leak": (x, x + 5, 0.5, 3)}
    watch = wx.ZoneWatch(zone, n_normal=YEAR).fit(found)
    return fall, watch.n_alarms_


def draw(lapse, files):
    """Draw a zone without and with a leak."""
    zone = {"Real measurements": (20, 25, 0.5, 3)}
    figure, axes = plt.subplots(
        2, 1, figsize=(9, 6.6), sharey=True, layout="constrained"
    )
    wx.ZoneWatch(zone, n_normal=YEAR).fit(lapse).plot(ax=axes[0])
    wet = leak(lapse, files, 20, 80, 120, len(lapse.dates_) - 120)
    name = "The same, with a leak added from November 2016"
    zone = {name: zone["Real measurements"]}
    wx.ZoneWatch(zone, n_normal=YEAR).fit(wet).plot(ax=axes[1])
    dress(figure)
    path = IMAGES / "user_guide" / "watch_rochefort.png"
    figure.savefig(path, dpi=150, bbox_inches="tight")


def main():
    files = find_files(Path(sys.argv[1]))
    dates = list(files)
    with ProcessPoolExecutor(4) as pool:
        parts = [
            {d: files[d] for d in (dates[0], *dates[1 + k :: 4])}
            for k in range(4)
        ]
        lapse = join(list(pool.map(follow, parts)))
        print(f"{len(dates)} dates, {dates[0]} to {dates[-1]}")
        for limit, compare in product((None, 20), ("line", "alone")):
            watch = wx.ZoneWatch(
                ZONES, n_normal=YEAR, limit=limit, compare=compare
            ).fit(lapse)
            state = watch.history_["state"]
            state = state[state != "learning"]
            print(
                f"limit={limit}, compare={compare}: false alarm in "
                f"{(state == 'alarm').mean():.1%}, in "
                f"{watch.alarms_['zone'].nunique()} of {len(ZONES)} "
                "zones"
            )
        jobs = list(product(PLACES, FALLS, STARTS))
        tasks = [
            pool.submit(judge, lapse, files, *job) for job in jobs
        ]
        found = pd.DataFrame(
            [task.result() for task in tasks],
            columns=["fall", "alarm"],
        )
    print(found.groupby("fall")["alarm"].agg(["sum", "count"]))
    draw(lapse, files)


if __name__ == "__main__":
    main()
