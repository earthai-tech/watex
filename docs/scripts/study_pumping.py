"""Interpret a pumping test and a step test.

Usage:
    python study_pumping.py [test] [--rate 6] [--radius 25]
        [--static-level 12] [--steps file] [--limit 12]

The test needs the time (min) and the drawdown or the water level.
Leave --radius out when the level is that of the pumped borehole.
The results go to a new folder, "pumping_results". Without a file,
invented tests are used.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import watex as wx


def example():
    """Drawdown in the pumped borehole, and four steps."""
    test = pd.DataFrame(
        {
            "time": [1, 3, 10, 30, 100, 300, 1000, 2880],
            "drawdown": [3.1, 3.5, 3.9, 4.3, 4.7, 5.1, 5.5, 5.9],
        }
    )
    steps = pd.DataFrame(
        {"flow": [2, 4, 6, 8], "drawdown": [2.4, 5.5, 9.7, 14.7]}
    )
    return test, steps


def main():
    """Fit, draw and write."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", nargs="?")
    parser.add_argument("--rate", type=float, default=6)
    parser.add_argument("--radius", type=float)
    parser.add_argument("--static-level", type=float)
    parser.add_argument("--steps")
    parser.add_argument("--limit", type=float, default=7)
    given = parser.parse_args()
    results = Path("pumping_results")
    results.mkdir(exist_ok=True)
    data, steps = given.test, given.steps
    if data is None:
        data, steps = example()

    for method in ("theis", "cooper_jacob"):
        test = wx.PumpingTest(method=method).fit(
            data,
            pumping_rate=given.rate,
            radius=given.radius,
            static_level=given.static_level,
        )
        print(test.summary())
        ax = test.plot()
        ax.figure.savefig(results / f"{method}.png", dpi=200)
        plt.close(ax.figure)
        if given.radius is None:
            flow = test.long_term_yield(given.limit, years=10)
            print(f"Flow for ten years: {flow:.1f} m3/h")

    if steps is not None:
        borehole = wx.StepDrawdownTest().fit(
            steps, static_level=given.static_level
        )
        print(borehole.summary())
        flows = np.linspace(0, borehole.data_["flow"].max(), 11)[1:]
        table = pd.DataFrame(
            {
                "flow": flows,
                "drawdown": borehole.predict(flows),
                "efficiency": borehole.efficiency(flows),
            }
        )
        table.round(2).to_csv(results / "flows.csv", index=False)
        ax = borehole.plot()
        ax.figure.savefig(results / "steps.png", dpi=200)


if __name__ == "__main__":
    main()
