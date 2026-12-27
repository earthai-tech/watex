"""Draw the figures of the page about the blasts of a quarry."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from _look import dress

import watex as wx

IMAGES = Path(__file__).parents[1] / "source/images/user_guide"
BLASTS = pd.DataFrame(
    {
        "distance": [150, 220, 300, 410, 520, 260, 350, 180],
        "charge": [40, 60, 45, 80, 60, 75, 50, 30],
        "speed": [11.9, 5.6, 3.9, 2.6, 1.3, 7.4, 1.9, 5.2],
    }
)


def main():
    """Draw the law, the charge and the map."""
    law = wx.BlastVibration("cote d'ivoire").fit(BLASTS)
    for kind in ("law", "charge"):
        figure = law.plot(kind).figure
        dress(figure)
        figure.savefig(
            IMAGES / f"blast_{kind}.png", dpi=110, bbox_inches="tight"
        )
        plt.close(figure)
    corners = pd.DataFrame(
        {
            "easting": [295750, 296050, 296070, 295810],
            "northing": [654150, 654150, 654370, 654410],
        }
    )
    # An invented quarry. This part needs the internet.
    places = wx.load_places(corners, crs=32630)
    near = wx.BlastSurroundings(rules="cote d'ivoire")
    near.fit(corners, places)
    figure = near.plot(background="satellite").figure
    dress(figure)
    figure.savefig(
        IMAGES / "blast_around.png", dpi=110, bbox_inches="tight"
    )
    plt.close(figure)
    holes = {
        "diameter": 89,
        "density": 0.85,
        "burden": 3,
        "stemming": 2.5,
        "charge": 60,
    }
    part = [(295800, 654160), (295900, 654160)]
    part += [(295900, 654200), (295800, 654200)]
    zones = wx.BlastZones().fit(near, holes, blast=part)
    for kind, name in (("map", "zones"), ("throw", "throw")):
        figure = zones.plot(kind).figure
        dress(figure)
        figure.savefig(
            IMAGES / f"blast_{name}.png", dpi=110, bbox_inches="tight"
        )
        plt.close(figure)
    draw_shift()
    draw_plant(near, corners)


def draw_shift():
    """Draw four marks, the last one with a wrong GPS."""
    marks = pd.DataFrame(
        {
            "name": ["crossing", "bridge", "school", "church"],
            "easting": [512, 1009, 311, 860],
            "northing": [408, 712, 1006, 180],
            "map_easting": [500, 1000, 300, 800],
            "map_northing": [400, 700, 1000, 180],
        }
    )
    figure = wx.MapShift().fit(marks).plot().figure
    dress(figure)
    figure.savefig(
        IMAGES / "blast_shift.png", dpi=110, bbox_inches="tight"
    )
    plt.close(figure)


def draw_plant(near, corners):
    """Draw the places for the plant of the invented quarry."""
    relief = wx.load_relief(corners, crs=32630)
    plant = wx.PlantSites(wind_from=225, random_state=0)
    figure = plant.fit(near, relief).plot().figure
    dress(figure)
    figure.savefig(
        IMAGES / "blast_plant.png", dpi=110, bbox_inches="tight"
    )
    plt.close(figure)


if __name__ == "__main__":
    main()
