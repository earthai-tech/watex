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


if __name__ == "__main__":
    main()
