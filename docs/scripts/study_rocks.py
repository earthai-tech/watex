"""Fit the laws of rock physics on your samples.

Usage:
    python study_rocks.py [samples] [--spectrum file]

The samples need the columns porosity (0 to 1), resistivity and
water_resistivity (ohm.m), and cation_exchange if they have clay.
The spectrum needs frequency (Hz), resistivity (ohm.m) and phase
(mrad). The results go to a new folder, "rocks_results". Without
files, invented samples are used.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from watex.petrophysics import (
    ArchieModel,
    ColeCole,
    DebyeDecomposition,
    WaxmanSmitsModel,
)


def example():
    """Seven samples of a sandstone with clay."""
    return pd.DataFrame(
        {
            "porosity": [0.10, 0.13, 0.16, 0.19, 0.22, 0.26, 0.30],
            "resistivity": [974, 880, 328, 330, 218, 231, 132],
            "water_resistivity": 20,
            "cation_exchange": [0.8, 0.1, 1.2, 0.4, 0.9, 0.2, 0.6],
        }
    )


def save(model, path):
    """Draw a model in a file."""
    ax = model.plot()
    ax.figure.savefig(path, dpi=200)
    plt.close(ax.figure)


def main():
    """Fit the samples, then the spectrum."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", nargs="?")
    parser.add_argument("--spectrum")
    given = parser.parse_args()
    results = Path("rocks_results")
    results.mkdir(exist_ok=True)
    table = example()
    if given.samples is not None:
        table = pd.read_csv(given.samples)
    data = [
        table[name]
        for name in ("porosity", "resistivity", "water_resistivity")
    ]
    laws = {"archie": ArchieModel().fit(*data)}
    if "cation_exchange" in table:
        laws["waxman_smits"] = WaxmanSmitsModel().fit(
            *data, table["cation_exchange"]
        )
    for name, law in laws.items():
        print(law.summary())
        law.intervals_.to_csv(results / f"{name}.csv")
        save(law, results / f"{name}.png")
    if laws["archie"].misfit_ > 2:
        print("Archie's law does not explain these samples: they")
        print("have clay, or fractures, or several rocks.")

    if given.spectrum is not None:
        table = pd.read_csv(given.spectrum)
        names = ("frequency", "resistivity", "phase")
        curve = [table[name] for name in names]
        for model in (ColeCole(), DebyeDecomposition()):
            print(model.fit(*curve).summary())
            save(model, results / f"{type(model).__name__}.png")


if __name__ == "__main__":
    main()
