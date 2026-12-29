"""Invert three real sites whose data are open, in three dimensions.

A slag heap with 577 electrodes over hills, water that goes down
in the soil of a slope, and four boreholes. The data come from
https://github.com/gimli-org/example-data (CC BY 4.0). Get it, and give
the path of its folder ert, then the names of the sites to do:

    python check_real_sites.py example-data/ert heap water boreholes

The heap takes some minutes and 8 GB of memory.
"""

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _look import dress

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"
LEVELS = [-45, -35, -25, -15, -5, 5, 15, 25, 35, 45]
SURVEYS = (0, 1, 4, 10, 40)
PLACES = {
    "rain": (1.2, 2.6),
    "down the slope": (3, 4),
    "away": (4.5, 5.5),
}


def save(figure, name):
    dress(figure)
    file = IMAGES / "user_guide" / name
    figure.savefig(file, dpi=130, bbox_inches="tight")
    plt.close(figure)


def tell(name, model, start):
    print(
        f"{name}: {model.n_data_} measurements, misfit "
        f"{model.misfit_:.1f} %, mean difference "
        f"{model.abs_error_:.1f} %, {time.time() - start:.0f} s"
    )


def hide(site, part=0.1):
    """Return the rows to use, and those to predict."""
    hidden = np.random.default_rng(0).random(len(site)) < part
    return ~hidden, hidden


def do_heap(folder):
    """An old heap of slag, with real hills."""
    site = wx.read_ert3d(folder / "slagdump3d.ohm")
    print(site)
    start = time.time()
    model = wx.ERT3D().fit(site)
    tell("Slag heap", model, start)
    figure = plt.figure(figsize=(11, 7), layout="constrained")
    axes = figure.subplots(2, 2)
    ground = axes[0, 0]
    x, y, z = site.points.T
    shown = ground.scatter(x, y, c=z, s=9, cmap="terrain")
    figure.colorbar(shown, ax=ground, label="Elevation (m)")
    ground.set_aspect("equal")
    ground.set_title("577 electrodes")
    ground.set_ylabel("Northing (m)")
    maps = [axes[0, 1], axes[1, 0], axes[1, 1]]
    model.block_.plot_depths([1, 3.5, 7], axes=maps)
    save(figure, "volume_slag_heap.png")


def do_water(folder):
    """Water that was rained on a slope of soil, survey by survey."""
    files = {
        f"Survey {number}": folder
        / "Huebner2017"
        / f"{number:03d}.dat"
        for number in SURVEYS
    }
    start = time.time()
    lapse = wx.TimeLapse3D(wx.ERT3D(depth=2)).fit(files)
    tell("First survey", lapse.ert_, start)
    print(lapse.quality_.round(1).to_string())
    for depth in (
        (0, 0.2),
        (0.2, 0.5),
        (0.5, 0.8),
        (0.8, 1.1),
        (1.1, 1.4),
    ):
        for name, easting in PLACES.items():
            zone = lapse.zone(easting, (0.8, 2), depth)
            print(name, depth, zone["change"].round().to_dict())
    figure = lapse.plot(depths=[0.1, 0.4, 0.8], levels=LEVELS)
    save(figure, "volume_infiltration.png")


def do_boreholes(folder):
    """Four boreholes, with electrodes in each of them."""
    site = wx.read_ert3d(folder / "crosshole3d.dat")
    print(site, site.log)
    start = time.time()
    model = wx.ERT3D().fit(site)
    tell("Boreholes", model, start)
    seen, hidden = hide(site)
    again = wx.ERT3D().fit(site.select(seen))
    block = model.block_
    print(block, again.misfit_, hidden.sum())
    middle = block.depth[-1] * np.array([0.25, 0.5, 0.75])
    figure = plt.figure(figsize=(12, 4), layout="constrained")
    axes = figure.subplots(1, 3)
    block.plot_depths(middle, electrodes=site.points, axes=axes)
    save(figure, "volume_boreholes.png")


if __name__ == "__main__":
    place = Path(sys.argv[1])
    for chosen in sys.argv[2:] or ("heap", "water", "boreholes"):
        globals()[f"do_{chosen}"](place)
