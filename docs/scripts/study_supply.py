"""Water needs, capacity and priority of your villages.

Usage:
    python study_supply.py [villages.csv] [--growth 3]

The file needs the columns site, population and flow (m3/h). It can
have growth and decline (percent each year), litres, hours,
dry_season (0 to 1), outage_days, distance (m), queue_time (min) and
the other columns that PriorityIndex knows. Leave a cell empty when
the value is not known. The results go to a new folder,
"supply_results". Without a file, invented villages are used.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import watex as wx
from watex.exceptions import SurveyError


def example():
    """Six invented villages."""
    return pd.DataFrame(
        {
            "site": ["A", "B", "C", "D", "E", "F"],
            "population": [800, 2000, 2600, 1500, 3100, 1200],
            "flow": [6.0, 5.8, 4.0, np.nan, 11.0, 3.4],
            "dry_season": [0.9, 0.7, 0.8, 1, 0.9, 0.6],
            "outage_days": [5, 40, 10, np.nan, 15, 60],
            "distance": [150, 400, 900, 700, 300, 600],
            "queue_time": [10, 35, 55, np.nan, 20, 50],
        }
    )


def save(ax, path):
    """Write a figure in a file."""
    ax.figure.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(ax.figure)


def main():
    """Calculate the forecast, then the ranking."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("villages", nargs="?")
    parser.add_argument("--growth", type=float, default=3)
    parser.add_argument("--decline", type=float, default=1)
    parser.add_argument("--litres", type=float, default=20)
    given = parser.parse_args()
    results = Path("supply_results")
    results.mkdir(exist_ok=True)
    table = (
        example()
        if given.villages is None
        else pd.read_csv(given.villages, sep=None, engine="python")
    )

    supply = wx.SupplyForecast(
        growth=given.growth,
        decline=given.decline,
        litres=given.litres,
    ).fit(table)
    found = supply.to_frame()
    print(found.round(2).to_string(index=False))
    print(*supply.fit_log_, sep="\n")
    found.to_csv(results / "villages.csv", index=False)
    supply.forecast_.to_csv(results / "forecast.csv", index=False)
    save(supply.plot(), results / "risk.png")
    short = found.sort_values("years_left")["site"].iloc[0]
    save(supply.plot("site", site=short), results / "first.png")

    survey = supply.data_[["site"]].join(
        table.drop(columns="site", errors="ignore").reset_index(
            drop=True
        )
    )
    survey["deficit_chance"] = supply.deficit_chance_
    try:
        index = wx.PriorityIndex(n_first=3).fit(survey)
    except SurveyError as error:
        print(f"No ranking: {error}")
        return
    print(index.ranking_.round(2).to_string())
    print(*index.fit_log_, sep="\n")
    index.ranking_.to_csv(results / "priority.csv")
    save(index.plot(), results / "priority.png")


if __name__ == "__main__":
    main()
