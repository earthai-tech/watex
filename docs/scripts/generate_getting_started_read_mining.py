"""Draw the figure of the page about the files of mines.

It downloads Wolfpass, an example of Leapfrog (21 MB).
"""

import sys
import tempfile
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt

import watex as wx

SOURCE = (
    "https://raw.githubusercontent.com/OpenGeoVis/omfvista/HEAD/"
    "assets/test_file.omf"
)
IMAGES = Path(__file__).parents[1] / "source/images/getting_started"
LINE = [(444600, 493250), (445900, 494150)]
ROCKS = [
    "Topography",
    "Early Diorite",
    "Intermineral diorite",
    "Dacite",
    "Basement",
]


def main():
    """Draw the map and the section."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "wolfpass.omf"
        if len(sys.argv) > 1:
            path = Path(sys.argv[1])
        else:
            urllib.request.urlretrieve(SOURCE, path)
        site = wx.read_model(path)
    fig, (left, right) = plt.subplots(
        1,
        2,
        figsize=(11, 4.6),
        width_ratios=[1, 1.5],
        layout="constrained",
    )
    site.plot(["collar", "wolfpass_WP_assay", "Block Model"], ax=left)
    left.plot(*zip(*LINE, strict=True), "k-", lw=2)
    left.legend(
        left.get_legend_handles_labels()[0],
        ["Collars", "Boreholes", "Block model"],
        fontsize="small",
        loc="lower left",
    )
    left.tick_params(axis="x", rotation=30)
    site.plot_cut(LINE, ROCKS, ax=right)
    right.set(xlabel="Distance (m)", ylabel="Elevation (m)")
    right.autoscale()
    right.legend(fontsize="small", loc="upper left")
    fig.savefig(IMAGES / "read_mining_files.png", dpi=170)


if __name__ == "__main__":
    main()
