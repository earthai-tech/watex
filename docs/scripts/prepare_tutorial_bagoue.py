"""Write the two files of the Bagoue tutorial from the published data.

Download the archive of https://doi.org/10.5281/zenodo.5571534, extract
it, and give the workbook of Gbalo:

    python prepare_tutorial_bagoue.py "DONNEES GBALO.xlsx"

It needs openpyxl. The values are those of the workbook. Only the
layout changes: one table for the eleven profiles, and MN/2 written on
each row of the soundings.
"""

import re
import sys
from pathlib import Path

import pandas as pd

DATA = (
    Path(__file__).parents[1]
    / "source"
    / "user_guide"
    / "tutorials"
    / "bagoue"
    / "data"
)


def read_profiles(sheets):
    """Join the sheets L1 to L11 in one table."""
    tables = []
    for name, sheet in sheets.items():
        if not re.fullmatch(r"L\d+", name.strip()):
            continue
        table = sheet.iloc[1:, :4].apply(
            pd.to_numeric, errors="coerce"
        )
        table.columns = [
            "station",
            "easting",
            "northing",
            "resistivity",
        ]
        table = table.dropna(subset=["station", "resistivity"])
        table.insert(0, "line", int(name.strip()[1:]))
        tables.append(table)
    table = pd.concat(tables).sort_values(
        "line", kind="stable", ignore_index=True
    )
    whole = ["station", "easting", "resistivity"]
    return table.astype(dict.fromkeys(whole, int))


def read_soundings(sheets):
    """Read the sheet SE, where an empty MN/2 repeats the last one."""
    table = sheets["SE"].iloc[1:, :6]
    table = table.apply(pd.to_numeric, errors="coerce")
    table.columns = ["AB/2", "MN/2", "SE1", "SE2", "SE3", "SE4"]
    table = table.dropna(subset=["AB/2"])
    table["MN/2"] = table["MN/2"].ffill()
    return table.astype({c: int for c in table if c != "MN/2"})


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    book = pd.read_excel(sys.argv[1], sheet_name=None, header=None)
    book = {name.strip(): sheet for name, sheet in book.items()}
    DATA.mkdir(parents=True, exist_ok=True)
    read_profiles(book).to_csv(
        DATA / "gbalo_profiles.csv", index=False
    )
    read_soundings(book).to_csv(
        DATA / "gbalo_soundings.csv", index=False
    )
