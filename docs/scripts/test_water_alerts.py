"""Test the alerts on your own record, with invented pollutions.

Usage:
    python test_water_alerts.py [records.csv] [--quantity turbidity]
        [--times 4] [--slow] [--sensitivity 3]

Pollutions are added to copies of the record, 20 days apart and
outside the floods. WATex then looks for them. Without a file, the
turbidity of the Mara River is used.
"""

import argparse

import numpy as np

import watex as wx
from watex.datasets import load_mara


def add(table, name, rows, size, times, slow):
    """Return a copy of the record with a pollution at some rows."""
    out = table.copy()
    values = out[name].to_numpy(dtype=float, copy=True)
    shape = np.full(size // 2, np.log(times))
    if slow:
        # A day to arrive, then a day at its top.
        shape = np.minimum(1, np.arange(1, 2 * size + 1) / size)
        shape = np.log(times) * shape
    for row in rows:
        part = slice(row, row + len(shape))
        values[part] *= np.exp(shape[: len(values[part])])
    out[name] = values
    return out


def main():
    """Count the false alerts and the pollutions that are seen."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="?")
    parser.add_argument("--quantity", default="turbidity")
    parser.add_argument("--times", type=float, default=4)
    parser.add_argument("--slow", action="store_true")
    parser.add_argument("--sensitivity", type=float, default=3)
    given = parser.parse_args()
    watch = wx.WaterWatch(sensitivity=given.sensitivity)
    table = load_mara() if given.records is None else given.records
    table = wx.read_station(table)
    keep = ("date", given.quantity, "level", "flow", "rain")
    table = table[[c for c in table if c in keep]]
    watch.fit(table)
    table, states = watch.data_, watch.states_
    step = table["date"].diff().median().total_seconds()
    day = round(86400 / step)
    learned = ~states["learning"] & table[given.quantity].notna()
    months = learned.sum() / day / 30
    print(f"Record: {months:.1f} months after the learning")
    print(f"False alerts in a month: {watch.orange_ / months:.2f}")

    usual = (states["state"] == "green") & ~states["flood"]
    usual = usual.to_numpy()
    seen = total = 0
    for first in range(20 * day, 40 * day, 4 * day):
        rows = np.arange(first, len(table) - 3 * day, 20 * day)
        rows = [r for r in rows if usual[r - 1 : r + 2].all()]
        copy = add(
            *(table, given.quantity, rows, day),
            *(given.times, given.slow),
        )
        found = wx.WaterWatch(sensitivity=given.sensitivity)
        found = found.fit(copy).states_["state"].eq("orange")
        found = found.to_numpy()
        last = 2 * day if given.slow else day // 2
        seen += sum(found[r : r + last].any() for r in rows)
        total += len(rows)
    print(f"Pollutions seen: {seen} of {total}")


if __name__ == "__main__":
    main()
