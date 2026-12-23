"""Write the files of the tutorial on the Fengjiaping landslide.

The archive is https://doi.org/10.5281/zenodo.17010708. Give its
folder, with the four `L1.csv` to `L4.csv` of "Raw ERT" beside the
others:

    python docs/scripts/study_landslide.py /path/to/archive
"""

import sys
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parents[1] / (
    "source/user_guide/tutorials/landslide/data"
)
#: Distance between two electrodes in the instrument (m).
SPACING = {"L1": 2, "L2": 1, "L3": 1, "L4": 1}


def main(folder):
    """Write a table for each line, and one for the electrodes."""
    places = []
    for name, spacing in SPACING.items():
        table = pd.read_csv(folder / f"{name}.csv", encoding="latin1")
        table.columns = ["resistivity", "a", "b", "m", "n"]
        poles = (table[["a", "b", "m", "n"]] - 1) * spacing
        poles["resistivity"] = table["resistivity"].round(4)
        poles.to_csv(DATA / f"{name}.csv", index=False)
        places.append(
            pd.read_csv(
                folder / f"Position_{name}.dat",
                header=None,
                usecols=[0, 1, 2],
                names=["easting", "northing", "elevation"],
            ).assign(line=name)
        )
    columns = ["line", "easting", "northing", "elevation"]
    pd.concat(places)[columns].to_csv(
        DATA / "electrodes.csv", index=False
    )
    pd.read_csv(
        folder / "SP_2-1-7_correct_temp_electrode.csv",
        header=None,
        names=["easting", "northing", "potential"],
    ).to_csv(DATA / "potential.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
