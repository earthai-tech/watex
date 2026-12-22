"""Find the layers under all the soundings of a file.

Usage: python study_ves.py [file]

The file has a column for AB/2 and one column of resistivities for
each sounding. The results go to a new folder, "ves_results": one
figure for each sounding, and the table "layers.csv". Without a
file, the four soundings of Boundiali are used.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import watex as wx
from watex.exceptions import WatexError
from watex.io import read_soundings

ERROR = 0.05  # usual error of the measurements


def choose_layers(sounding):
    """Return the model with the fewest layers that is good enough."""
    model = None
    for count in (2, 3, 4):
        try:
            found = wx.VerticalSounding(n_layers=count, error=ERROR)
            found.fit(sounding)
        except WatexError as error:
            print(f"  {count} layers: {error}")
            break
        print(f"  {count} layers: misfit {found.misfit_:.1f} %")
        if model is None or found.misfit_ < model.misfit_:
            model = found
        if found.misfit_ <= 100 * ERROR:
            break
    return model


def main(file=None):
    """Fit, draw and compare the soundings."""
    if file is None:
        file = wx.datasets.load_boundiali(sounding=None)
    results = Path("ves_results")
    results.mkdir(exist_ok=True)
    tables = {}
    for name, sounding in read_soundings(file).items():
        print(name)
        model = choose_layers(sounding)
        if model is None:
            continue
        for note in model.fit_log_:
            print("  ", note)
        tables[name] = model.layers_
        ax = model.plot()
        ax.figure.savefig(results / f"{name}.png", dpi=200)
        plt.close(ax.figure)
    layers = pd.concat(tables, names=["sounding", "layer"])
    layers.to_csv(results / "layers.csv")
    print(layers.round(1).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:2])
