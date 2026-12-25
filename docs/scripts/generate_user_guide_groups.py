"""Draw the figures of the page on the comparison of small groups."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress

import watex as wx

SOURCE = Path(__file__).parents[1] / "source"
IMAGES = SOURCE / "images"
DATA = SOURCE / "user_guide" / "hydrogeology" / "data"
# Content of sea water and of the fresh water of the rivers (mg/L).
SEA = {"Cl": 19350, "Na": 10760, "SO4": 2710, "Mg": 1290}
FRESH = {"Cl": 12, "Na": 9, "SO4": 6, "Mg": 4}
# Median of each metal in the two rivers, and what is detected (mg/L).
METALS = {
    "Fe": (0.45, 0.80, 0.02),
    "Mn": (0.05, 0.13, 0.006),
    "Zn": (0.03, 0.03, 0.01),
    "Pb": (0.004, 0.006, 0.005),
    "Cd": (0.001, 0.001, 0.02),
}


def write_metal(value, limit):
    """Write a content as a laboratory does."""
    return f"<{limit:g}" if value < limit else f"{value:.2g}"


def make_rivers(seed=4):
    """Invent one campaign on two rivers near the sea."""
    random = np.random.default_rng(seed)
    parts = []
    for i, (name, n, sea) in enumerate(
        (("North", 16, 0.015), ("South", 4, 0.045))
    ):
        # The first station is the closest to the sea.
        distance = np.sort(random.uniform(0.2, 12, n)).round(1)
        share = sea * np.exp(-distance / 12)
        share = share * np.exp(0.35 * random.normal(size=n))
        part = pd.DataFrame(
            {
                "station": [f"{name[0]}{k}" for k in range(1, n + 1)],
                "river": name,
                "distance": distance,
                "pH": (6.8 + 0.35 * random.normal(size=n)).round(2),
                "oxygen": (
                    6.2 - 0.8 * i + 0.4 * random.normal(size=n)
                ).round(2),
            }
        )
        for ion, content in SEA.items():
            mixed = share * content + (1 - share) * FRESH[ion]
            noise = np.exp(0.04 * random.normal(size=n))
            part[ion] = (mixed * noise).round(1)
        for metal, (*medians, limit) in METALS.items():
            found = medians[i] * np.exp(0.5 * random.normal(size=n))
            part[metal] = [write_metal(v, limit) for v in found]
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def make_seasons(n=9, seed=1):
    """Invent the same stations in the flood and the dry season."""
    random = np.random.default_rng(seed)
    usual = random.normal(size=(n, 2))
    parts = []
    for season, chloride, iron in (
        ("flood", 180, 0.9),
        ("dry", 420, 0.8),
    ):
        noise = random.normal(size=(n, 2))
        parts.append(
            pd.DataFrame(
                {
                    "station": [f"N{k}" for k in range(1, n + 1)],
                    "season": season,
                    "Cl": (
                        chloride
                        * np.exp(0.8 * usual[:, 0] + 0.2 * noise[:, 0])
                    ).round(),
                    "Fe": (
                        iron
                        * np.exp(0.5 * usual[:, 1] + 0.2 * noise[:, 1])
                    ).round(2),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def save(ax, name):
    """Write a figure of the page."""
    file = IMAGES / "user_guide" / f"{name}.png"
    dress(ax.figure)
    ax.figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(ax.figure)


def write_files():
    """Write the invented files that a reader can download."""
    make_rivers().to_csv(DATA / "two_rivers.csv", index=False)
    make_seasons().to_csv(DATA / "two_seasons.csv", index=False)


def make_figures():
    """The differences, one metal and the next campaign."""
    study = wx.GroupComparison(group="river").fit(
        DATA / "two_rivers.csv"
    )
    save(study.plot(), "groups_differences")
    save(study.plot("samples", quantity="Pb"), "groups_samples")
    save(study.plot("campaign"), "groups_campaign")


if __name__ == "__main__":
    write_files()
    make_figures()
