"""Draw the figures of the pages about a laboratory table."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import watex as wx

SOURCE = Path(__file__).parents[1] / "source"
DATA = SOURCE / "user_guide" / "hydrogeology" / "data"


def make_lagoon(seed=4, number=24):
    """Invent a survey around a lagoon, with the usual traps."""
    random = np.random.default_rng(seed)

    def about(part):
        return np.exp(part * random.normal(size=number))

    sea = np.exp(random.uniform(np.log(0.001), np.log(0.08), number))
    batch = np.array(["May", "June"])[np.arange(number) % 2]
    chloride = (19000 * sea + 15) * about(0.05)
    salt = (52000 * sea + 110) * about(0.05)
    muddy = 9 * about(0.6)
    table = pd.DataFrame(
        {
            "site": [f"L{i + 1}" for i in range(number)],
            "batch": batch,
            "EC probe (µS/cm)": salt.round(0),
            "EC (µS/cm)": (salt * about(0.04)).round(0),
            "pH": (7 + 0.3 * random.normal(size=number)).round(2),
            "turbidity": muddy.round(1),
            "Ca": ((400 * sea + 10) * about(0.05)).round(1),
            "Mg": ((1280 * sea + 4) * about(0.05)).round(1),
            "Cl": chloride.round(0),
            "Fe": (0.9 * about(0.25)).round(2),
            "Mn": (0.004 * salt**0.45 * about(0.35)).round(3),
            "Cd": (0.012 * random.normal(size=number)).round(3) + 0.0,
        }
    )
    # A sodium that nobody measured.
    table.insert(8, "Na", (0.35 * table["Cl"]).round(1))
    # Two typing errors of the field book.
    table.loc[[6, 15], "EC probe (µS/cm)"] /= 10
    table["EC probe (µS/cm)"] = table["EC probe (µS/cm)"].round(0)
    # The second batch lost half of its iron.
    table.loc[batch == "June", "Fe"] *= 0.5
    table["Fe"] = table["Fe"].round(2)
    return table


def save(ax, name):
    """Save a figure where the page looks for it."""
    file = SOURCE / "images" / "user_guide" / name
    ax.figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(ax.figure)


def main():
    """Write the survey and draw the figures."""
    make_lagoon().to_csv(DATA / "lagoon.csv", index=False)
    check = wx.LabCheck(limits={"Cd": 0.02}, batch="batch").fit(
        DATA / "lagoon.csv"
    )
    save(check.plot(), "lab_check.png")
    rule = wx.FieldEstimator(
        "Mn", predictors=["EC (µS/cm)", "pH", "turbidity"]
    ).fit(check.table_)
    save(rule.plot(), "field_estimate.png")


if __name__ == "__main__":
    main()
