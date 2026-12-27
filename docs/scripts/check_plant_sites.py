"""Check the places of PlantSites with another relief.

WATex chooses on the Terrain Tiles (SRTM, 2000). The slopes of these
places are then read on Copernicus GLO-30 (2011 to 2015), which WATex
did not see. It needs the internet, and rasterio, and reads 40 MB:

    python docs/scripts/check_plant_sites.py
"""

import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import map_coordinates, uniform_filter

import watex as wx
from watex.blasting._relief import find_slope
from watex.utils.geo import to_latlon

NAME = "Copernicus_DSM_COG_10_N05_00_W005_00_DEM"
OTHER = (
    f"https://copernicus-dem-30m.s3.amazonaws.com/{NAME}/{NAME}.tif"
)


def main():
    """Compare the slopes on invented quarries of the south-east."""
    random = np.random.default_rng(3)
    with rasterio.open(OTHER) as file:
        elevation, turn = file.read(1), ~file.transform
    gaps, slopes, open_ground = [], [], []
    for _ in range(24):
        x, y = random.uniform((280_000, 575_000), (380_000, 655_000))
        quarry = [(x, y), (x + 200, y), (x + 200, y + 150)]
        relief = wx.load_relief(quarry, crs=32630, within=1500)
        shape = (-1, relief["easting"].nunique())
        latitude, longitude = to_latlon(
            relief["easting"], relief["northing"], epsg=32630
        )
        column, row = turn * (longitude, latitude)
        other = map_coordinates(
            elevation, [row - 0.5, column - 0.5], order=1
        )
        ours, theirs = (
            uniform_filter(find_slope(z.reshape(shape), 30, 45), 5)
            for z in (relief["elevation"].to_numpy(), other)
        )
        gaps.append((ours - theirs).std())
        road = pd.DataFrame(
            {"kind": ["road"], "easting": [x + 900], "northing": [y]}
        )
        near = wx.BlastSurroundings().fit(quarry, road)
        plant = wx.PlantSites(random_state=0).fit(near, relief)
        allowed = plant._open["crusher"]
        open_ground.append((theirs[allowed] <= 10).mean())
        for site in plant.sites_.query(
            "part == 'crusher'"
        ).itertuples():
            away = np.hypot(
                relief["easting"] - site.easting,
                relief["northing"] - site.northing,
            )
            slopes.append(theirs.flat[away.argmin()])
    print(f"Difference of the slopes: {np.mean(gaps):.1f} %")
    good = np.mean(np.array(slopes) <= 10)
    print(f"Places under 10 %: {good:.0%} of {len(slopes)}")
    print(f"Allowed ground under 10 %: {np.mean(open_ground):.0%}")


if __name__ == "__main__":
    main()
