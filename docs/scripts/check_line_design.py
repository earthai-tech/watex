"""Check the advice of LineDesign on grounds that it never saw.

Usage:
    python check_line_design.py [--cases 24] [--workers 4]

For invented targets, LineDesign uses five grounds to say which plans
see the target. Here each plan then meets 12 new grounds, whose
natural changes are two times stronger. It takes about 25 minutes.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import watex as wx
from watex.geophysics.ert import _design


def try_case(seed, later=12):
    """Return what was said and what then happened."""
    rng = np.random.default_rng(seed)
    low, high = rng.uniform(20, 200), rng.uniform(300, 2000)
    target, rock = (low, high) if rng.random() < 0.7 else (high, low)
    options = {
        "top": round(rng.uniform(2, 18), 1),
        "width": round(rng.uniform(5, 25), 1),
        "noise": round(float(np.exp(rng.uniform(-3, 1))), 2),
        "channels": int(rng.choice([1, 4, 10])),
    }
    if rng.random() < 0.5:
        options["cover"] = (rng.uniform(1, 6), rng.uniform(20, 400))
    said = wx.LineDesign(
        target, rock, **options, random_state=seed, verbose=0
    ).fit()
    usual = _design._make_changes
    _design._make_changes = lambda *a: usual(*a) ** 2
    try:
        then = wx.LineDesign(
            target,
            rock,
            **options,
            n_trials=later,
            random_state=seed + 1000,
            verbose=0,
        ).fit()
    finally:
        _design._make_changes = usual
    table = said.plans_[["array", "seen", "false", "minutes"]].copy()
    table["then"] = then.plans_["seen"]
    table["then_false"] = then.plans_["false"]
    table["best"] = table.index == said.best_
    options["cover"] = options.get("cover", (0, 0))[0]
    print("case", seed, "done", flush=True)
    return table.assign(case=seed, **options).reset_index()


def main():
    """Try all the cases."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, default=24)
    parser.add_argument("--workers", type=int, default=4)
    given = parser.parse_args()
    with ProcessPoolExecutor(given.workers) as pool:
        rows = pd.concat(pool.map(try_case, range(given.cases)))
    rows.to_csv("line_design_checked.csv", index=False)
    good = rows["seen"] >= 80
    print("Plans said to be good:", good.sum())
    later = rows["then"].groupby(good).mean().round(0)
    print("  seen later:", later.get(True), "%")
    print("Plans said to be poor:", (~good).sum())
    print(
        "  seen later:", rows.loc[~good, "then"].mean().round(0), "%"
    )
    agree = good == (rows["then"] >= 80)
    print("Same advice later:", round(100 * agree.mean()), "%")
    print("False targets:", rows["then_false"].mean().round(1), "%")
    table = rows.groupby("array")[["seen", "then", "minutes"]]
    print(table.mean().round(0))


if __name__ == "__main__":
    main()
