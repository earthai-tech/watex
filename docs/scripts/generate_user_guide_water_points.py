"""Draw the figures of the page on the lists of water points."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"

VILLAGES = pd.DataFrame(
    {
        "site": ["A", "B", "C", "D"],
        "longitude": [-5.2800, -5.3100, -5.2400, -5.3500],
        "latitude": [6.8200, 6.8400, 6.8000, 6.7900],
        "population": [800, 1900, 2600, 900],
        "queue_time": [10, 35, 55, 20],
    }
)
POINTS = pd.DataFrame(
    {
        "site": ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"],
        "longitude": [
            *(-5.28012, 6.84052, -5.31071, -5.24113),
            *(-5.24114, -5.35021, -5.23908, -5.31),
        ],
        "latitude": [
            *(6.82041, -5.30884, 6.84121, 6.80032),
            *(6.80032, 6.79114, 6.80213, 6.84),
        ],
        "type": [
            *("forage", "forage", "puits", "forage"),
            *("forage", "forage", "forage", "puits"),
        ],
        "status": [
            *("fonctionnel", "fonctionnel", "en panne", "saisonnier"),
            *("fonctionnel", "fonctionnel", "fonctionnel"),
            "fonctionnel",
        ],
        "flow": [4.2, 5.0, 1.5, 2.0, 2.5, np.nan, 3.1, 1.2],
        "depth": [62, 55, 12, 48, 48, 60, 51, 9],
        "static_level": [10, 8, 6, 60, 9, 11, 9, 4],
        "nitrate": [12, 8, np.nan, 81, 44, 5, np.nan, 20],
    }
)
CHANGES = {
    "dry year": {"flow_part": 0.7},
    "new borehole in C": {"add_flow": {"C": 5}, "from_year": 2},
    "both": {
        "flow_part": 0.7,
        "add_flow": {"C": 5},
        "from_year": 2,
    },
}


def save(ax, name):
    """Write a figure of the page."""
    file = IMAGES / "user_guide" / f"{name}.png"
    dress(ax.figure)
    ax.figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(ax.figure)


def make_figures():
    """The map, the scenarios, the reasons and the priority map."""
    points = POINTS.copy()
    # The longitude and the latitude of P2 are put right.
    points.loc[1, ["longitude", "latitude"]] = [-5.30884, 6.84052]
    model = wx.WaterPoints().fit(points, VILLAGES)
    save(model.plot(), "water_points_map")
    supply = wx.SupplyForecast(growth=3).fit(model.villages_)
    save(
        supply.plot("scenarios", changes=CHANGES),
        "supply_scenarios",
    )
    table = model.villages_.merge(supply.to_frame(), on="site")
    index = wx.PriorityIndex(n_first=2).fit(table)
    save(index.plot(view="reasons"), "supply_reasons")
    save(index.plot(view="map"), "supply_priority_map")


if __name__ == "__main__":
    make_figures()
