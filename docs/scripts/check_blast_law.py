"""Check the interval of BlastVibration on published blasts.

Four sites have a table of measures that anyone can read. The usual
doubt of the class was chosen with them, so they do not prove it: they
show what a smaller doubt would miss. Simulated sites come after.

    python docs/scripts/check_blast_law.py
"""

import numpy as np
import pandas as pd

import watex as wx

#: Distance (m), charge at the same time (kg) and speed (mm/s).
SITES = {
    # Limestone, El Perecil, Spain. https://core.ac.uk/download/491489489.pdf
    "Spain": """
        420 42.08 2.41, 370 42.08 2.41, 340 42.08 2.41, 590 42.08 0.70,
        340 42.08 2.16, 370 41.88 2.54, 380 41.55 1.84, 380 41.55 2.60,
        440 41.55 1.78, 340 42.25 2.22, 280 41.55 3.81, 340 41.55 2.35,
        330 53.55 7.11, 390 54.10 2.79, 450 41.55 1.14, 350 52.10 3.18,
        350 41.55 2.60, 400 41.55 1.91, 440 41.55 2.10, 370 41.55 1.84,
        360 41.55 3.05, 520 54.10 1.02""",
    # Limestone, Assiut, Egypt, the largest of three directions.
    # https://www.upet.ro/miningrevue/Vol_22_2016/Issue_4/
    "Egypt": """
        621 1070 6.4, 502 1215 8.0, 595 820 9.8, 529 830 16.6,
        587 1525 7.2, 500 1115 8.4, 687 910 7.5, 602 870 8.3,
        501 1265 11.1, 559 1155 8.0, 965 830 6.0, 770 1550 4.0,
        623 1060 8.1, 507 1050 10.0, 758 890 7.3, 822.3 1010 5.8,
        529.8 770 5.9, 718.5 1090 5.0""",
    # Hard rock, Perak, Malaysia.
    # https://ajol.info/index.php/fuoyejet/article/view/289981
    "Malaysia": """
        600 82.5 2.144, 600 67.5 1.738, 600 54.3 1.596, 600 45 1.243,
        600 84.7 2.225, 600 74 1.895, 600 59.4 1.657, 600 85.6 2.155,
        600 93.1 2.412, 600 55.2 1.564""",
    # Coal and its cover, Kamptee, India, sensor on the surface.
    # https://www.ultraenviro.com/nirm-vib-report.pdf
    "India": """
        88 56 28.8, 212 50 7.37, 77 56 31.1, 192 50 13.3, 272 50 6.98,
        287 50 3.05, 158 50 17.8, 229 50 3.56, 245 56 9.91, 276 43 6.3,
        170 43 4.95, 101 50 48.4, 167 50 9.65, 302 50 4.06""",
}
NAMES = ["distance", "charge", "speed"]


def read(text):
    """Return the table of a site."""
    rows = [row.split() for row in text.split(",")]
    return pd.DataFrame(rows, columns=NAMES).astype(float)


def hold(law, blasts):
    """Return the part of the blasts under the high end."""
    found = law.predict(blasts["distance"], blasts["charge"])
    high = found["speed_high"].to_numpy()
    return np.mean(blasts["speed"].to_numpy() < high)


def check_published(draws=100):
    """Learn on some blasts of a site, and look at the others."""
    random = np.random.default_rng(0)
    rows = {}
    for name, text in SITES.items():
        blasts = read(text)
        rows[name] = {}
        for count in (0, 3, 5, 8):
            some = []
            for _ in range(draws if count else 1):
                order = random.permutation(len(blasts))
                known = blasts.iloc[order[:count]] if count else None
                law = wx.BlastVibration().fit(known)
                some.append(hold(law, blasts.iloc[order[count:]]))
            rows[name][count] = np.mean(some)
    return pd.DataFrame(rows).T


def check_simulated(sites=400):
    """Return the chance to pass the limit with the given charge.

    The level, the exponent and the scatter of each site are not the
    ones of the class: they have flat chances, on a wider range.
    """
    random = np.random.default_rng(1)
    rows = []
    for _ in range(sites):
        level = np.log(1140) + random.uniform(-0.9, 0.9)
        slope = random.uniform(1.2, 2.0)
        scatter = random.uniform(0.15, 0.5)

        def fire(r, q, level=level, slope=slope, scatter=scatter):
            x = np.log(r / np.sqrt(q)) - np.log(20)
            noise = scatter * random.standard_normal(len(r))
            middle = level - 1.6 * np.log(20) - slope * x
            return np.exp(middle + noise)

        for count in (0, 5, 10, 30):
            r = random.uniform(100, 600, count)
            q = random.uniform(20, 120, count)
            known = {"distance": r, "charge": q, "speed": fire(r, q)}
            law = wx.BlastVibration().fit(
                pd.DataFrame(known) if count else None
            )
            charge = law.max_charge(400)["charge"][0]
            speed = fire(np.full(500, 400.0), np.full(500, charge))
            rows.append((count, charge, np.mean(speed > 10)))
    table = pd.DataFrame(rows, columns=["blasts", "charge", "passed"])
    out = table.groupby("blasts").agg(
        charge=("charge", "median"),
        passed=("passed", "mean"),
        worst=("passed", lambda v: np.quantile(v, 0.95)),
    )
    return out


if __name__ == "__main__":
    print("Blasts under the high end, by number of known blasts")
    print(check_published().round(2))
    print("Charge at 400 m (kg) and blasts over 10 mm/s")
    print(check_simulated().round(3))
