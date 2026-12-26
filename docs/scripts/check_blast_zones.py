"""Check the zones of BlastZones on published throws and accidents.

The papers with a table of each blast are rare, so some sites have
only their mean and their farthest rock. The first doubt of the class
was chosen with these sites, so they do not prove it. The accidents
were not used.

    python docs/scripts/check_blast_zones.py
"""

import numpy as np
import pandas as pd

import watex as wx

#: Copper mine of Sungun, Iran. Diameter (inch), burden (m), stemming
#: (m) and farthest rock (m). The explosive is not named: ANFO is used,
#: which gives the smallest calculated throw.
#: https://jme.shahroodut.ac.ir/article_2405.html
SUNGUN = """
    5 4 4.1 75, 5.5 4.5 4.1 40, 5 4.5 4.3 56, 5.5 4.5 4.3 62,
    5.5 4.5 3.6 50, 5 4 4.1 84, 5.5 4 4.1 85, 5.5 5 4 19,
    5.5 5 4.5 38, 4.5 4 4.1 72, 5.5 4.5 4.3 63, 5.5 4.5 4.3 52,
    5.5 4 4.1 82, 5 4 4.1 84, 5.5 4.5 3.6 50, 5.5 5 4.5 36,
    5.5 4.4 3.6 50, 5.5 4 3.2 54"""
#: Mean holes of a site: diameter (mm), burden, stemming, then the mean
#: and the farthest of its throws (m).
MEANS = {
    # https://jrti.eloracenter.org/jrti/article/view/6988
    "Padang, limestone, 30 blasts": (125.3, 3.42, 3.47, 92, 210.7),
    # https://doi.org/10.1515/geo-2022-0624
    "Borneo, sandstone, 60 blasts": (200, 7.5, 3.65, 48.4, 133.2),
}
#: Diameter (mm), burden or None, stemming (m) and distance of the rock
#: or of the victim (m).
ACCIDENTS = {
    # https://stacks.cdc.gov/view/cdc/9427
    "Illinois, 1989": (127, None, 3.05, 320),
    "Illinois, 1990": (121, 2.74, 1.52, 283),
    "Alabama, 1990": (229, 5.5, 3.05, 274),
    "West Virginia, 1992": (229, 5.5, 3.05, 229),
    # https://stacks.cdc.gov/view/cdc/8580
    "Tennessee, 1993": (184, 5.5, 3.35, 69),
    "Indiana, 1994": (171, 3.4, 2.3, 72),
    # https://doi.org/10.1007/s40033-020-00215-4
    "Bhurkunda, India, 2017": (160, 3.5, 3.5, 280),
}
QUARRY = [(0, 0), (100, 0), (100, 100), (0, 100)]


def find(
    diameter, burden, stemming, density=0.85, throws=None, **rule
):
    """Return the zones of these holes, without the least distance."""
    nothing = pd.DataFrame(columns=["kind", "easting", "northing"])
    rules = wx.BlastRules(people_distance=0, **rule)
    near = wx.BlastSurroundings(rules=rules).fit(QUARRY, nothing)
    holes = {
        "diameter": diameter,
        "burden": burden or stemming,
        "stemming": stemming,
        "density": density,
    }
    return wx.BlastZones().fit(near, holes, throws=throws)


def read_sungun():
    """Return the table of the blasts of Sungun."""
    rows = [r.split() for r in SUNGUN.split(",")]
    names = ["diameter", "burden", "stemming", "distance"]
    table = pd.DataFrame(rows, columns=names).astype(float)
    return table.assign(
        diameter=25.4 * table["diameter"], density=0.85
    )


def check_sites():
    """Compare the measured throws with the formula and the zones."""
    rows = []
    for blast in read_sungun().itertuples():
        found = find(blast.diameter, blast.burden, blast.stemming)
        rows.append(
            (
                blast.distance / found.throw_["careful"][0],
                blast.distance < found.machines_,
                blast.distance < found.people_,
            )
        )
    ratio, machines, people = np.transpose(rows)
    print("Sungun, 18 blasts: farthest rock / careful formula")
    print("  ", np.quantile(ratio, [0, 0.5, 1]).round(2))
    print("   in the zone of the machines", machines.mean())
    print("   in the zone of the people", people.mean())
    for name, (*hole, mean, far) in MEANS.items():
        found = find(*hole)
        careful = found.throw_["careful"][0]
        print(name, round(mean / careful, 2), round(far / careful, 2))
        print("   zones", found.machines_, found.people_, "rock", far)


def check_accidents():
    """Show where the victims were."""
    print("Accident, rock, formula, machines, people")
    for name, (*hole, far) in ACCIDENTS.items():
        found = find(*hole)
        careful = found.throw_["careful"][0]
        print(
            f"{name:24} {far:4} {careful:6.0f}"
            f" {found.machines_:6.0f} {found.people_:6.0f}",
            "" if far < found.people_ else "OUTSIDE",
        )


def check_learning(draws=200):
    """Learn on some blasts of Sungun, and look at the others."""
    random, table = np.random.default_rng(0), read_sungun()
    for count in (0, 3, 5, 10):
        held = []
        for _ in range(draws if count else 1):
            order = random.permutation(len(table))
            known = table.iloc[order[:count]] if count else None
            throw = find(140, 4.5, 4, throws=known)._throw
            for blast in table.iloc[order[count:]].itertuples():
                one = find(
                    blast.diameter, blast.burden, blast.stemming
                )
                far = throw.reach(one.throw_["careful"][0], 0.05)
                held.append(blast.distance < far)
        print(count, "records,", round(np.mean(held), 3), "under")


if __name__ == "__main__":
    check_sites()
    check_accidents()
    check_learning(20)
