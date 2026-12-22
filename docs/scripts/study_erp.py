"""Measure all the resistivity profiles of a folder.

Usage: python study_erp.py [folder]

Each CSV or Excel file of the folder is one line, with a station
and a resistivity in each row. The results go to a new folder,
"erp_results": one figure for each line, and the table "erp.csv".
Without a folder, the lines of Gbalo are used.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import watex as wx
from watex.exceptions import WatexError

# Places where drilling is not possible, for each line (m).
CONSTRAINTS = {"gbalo_3": {360: "waste site"}}


def find_lines(folder):
    """Return the name and the data, or the path, of each line."""
    if folder is None:
        return {
            f"gbalo_{i}": wx.datasets.load_gbalo(line=i)
            for i in (1, 2, 3)
        }
    kinds = {".csv", ".xlsx", ".xls"}
    files = sorted(Path(folder).iterdir())
    return {f.stem: f for f in files if f.suffix.lower() in kinds}


def main(folder=None):
    """Fit, draw and compare the lines."""
    results = Path("erp_results")
    results.mkdir(exist_ok=True)
    rows = {}
    for name, data in find_lines(folder).items():
        erp = wx.ResistivityProfiling(
            constraints=CONSTRAINTS.get(name)
        )
        try:
            erp.fit(data)
        except WatexError as error:
            print(f"{name} was left out: {error}")
            continue
        rows[name] = erp.to_frame().iloc[0]
        for note in erp.fit_log_:
            print(f"{name}: {note}")
        ax = erp.plot()
        ax.figure.savefig(results / f"{name}.png", dpi=200)
        plt.close(ax.figure)
    table = pd.DataFrame(rows).T.rename_axis("line")
    table.to_csv(results / "erp.csv")
    print(table.to_string())


if __name__ == "__main__":
    main(*sys.argv[1:2])
