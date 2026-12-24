"""Study the resistivity lines of a landfill, from files to targets.

Run it in the folder that holds ``positions.csv`` and the ``.dat``
files. It writes ``quality.csv``, ``sections.csv``, ``trough.csv``,
``tests.csv`` and one figure for each line.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import watex as wx

TESTS = [
    # line, stations (m), below (m), new resistivity (ohm.m)
    ("G2010", (155, 192), 35, 1000),
    ("G2010", (155, 192), 26, 1000),
    ("G2010", (155, 192), 20, 1000),
    ("G3010", (125, 135), 20, 200),
    ("G3010", (125, 135), 20, 20),
]


def change(ert, x, top, value):
    """Misfit (%) after a zone of the section is changed."""
    table = ert.section_
    zone = table["x"].between(*x) & (table["depth"] > top)
    rho = table["resistivity"].mask(zone, value).to_numpy()
    ground = wx.Ground2D(ert.mesh_, rho[ert.blocks_.cell])
    new = ground.simulate(ert.survey_, noise=0).to_frame()
    error = np.log(new["resistivity"].to_numpy() / ert.measured_)
    return 100 * np.sqrt(np.average(error**2, weights=ert.weight_))


def study(name, file):
    """Invert one line, draw it, and do its tests."""
    survey = wx.read_ert(file)
    values = survey.to_frame()["resistivity"]
    ert = wx.ERT(max_iter=20).fit(survey)
    ert.plot("section", title=name).figure.savefig(
        f"{name}.png", dpi=150
    )
    plt.close("all")
    quality = {
        "line": name,
        "negative": int((values <= 0).sum()),
        "misfit": ert.misfit_,
        "mean_difference": ert.abs_error_,
        "doubtful": ert.n_doubtful_,
    }
    tests = [
        {
            "line": name,
            "from": x[0],
            "to": x[1],
            "below": top,
            "value": value,
            "misfit": change(ert, x, top, value),
            "as_fitted": ert.misfit_,
        }
        for line, x, top, value in TESTS
        if line == name
    ]
    return ert.section_.assign(line=name), quality, tests


def find_trough(sections, positions):
    """Lowest resistivity at 16 to 27 m on the 2000 lines."""
    rows = []
    for name in positions.index[positions.index.str.startswith("G2")]:
        one = sections[
            (sections["line"] == name)
            & sections["depth"].between(16, 27)
            & sections["x"].between(80, 240)
        ]
        log = np.log(one["resistivity"]).groupby(one["x"]).mean()
        log = log.rolling(5, center=True).mean()
        row, part = positions.loc[name], log.idxmin() / 300
        east = row["end_easting"] - row["start_easting"]
        north = row["end_northing"] - row["start_northing"]
        rows.append(
            {
                "line": name,
                "station": log.idxmin(),
                "resistivity": np.exp(log.min()),
                "easting": row["start_easting"] + part * east,
                "northing": row["start_northing"] + part * north,
            }
        )
    return pd.DataFrame(rows).round(1)


def main():
    """Do the whole study."""
    positions = pd.read_csv("positions.csv", index_col="line")
    results = Parallel(n_jobs=-1)(
        delayed(study)(name, file)
        for name, file in positions["file"].items()
    )
    sections = pd.concat([r[0] for r in results], ignore_index=True)
    sections.to_csv("sections.csv", index=False)
    quality = pd.DataFrame([r[1] for r in results]).round(1)
    quality.to_csv("quality.csv", index=False)
    trough = find_trough(sections, positions)
    trough.to_csv("trough.csv", index=False)
    tests = pd.DataFrame([t for r in results for t in r[2]]).round(1)
    tests.to_csv("tests.csv", index=False)
    for title, table in (
        ("Quality of the lines", quality),
        ("Trough of the 2000 lines", trough),
        ("Tests: a zone is needed if the misfit rises", tests),
    ):
        print(f"\n{title}\n{table.to_string(index=False)}")


if __name__ == "__main__":
    main()
