"""Draw the figures of the pages about jar tests and sensors."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import watex as wx

SOURCE = Path(__file__).parents[1] / "source"
DATA = SOURCE / "user_guide" / "hydrogeology" / "data"


def save(ax, name):
    """Save a figure where the page looks for it."""
    file = SOURCE / "images" / "user_guide" / name
    ax.figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(ax.figure)


def main():
    """Draw one jar test, all of them, and two sensors."""
    jars = pd.DataFrame(
        {
            "dose": [10, 20, 30, 40, 50, 60],
            "settled turbidity": [38, 14, 6.0, 3.0, 2.4, 5.5],
        }
    )
    save(wx.JarTest(goal=5).fit(jars).plot(), "jar_test.png")
    plant = wx.simulate_plant()
    save(
        wx.JarTest(goal=5).fit(plant.jars).plot(), "jar_tests_all.png"
    )
    check = wx.SensorCheck(limits={"turbidity": (0, 1000)})
    check.fit(plant.records, samples=plant.samples)
    save(check.plot("turbidity"), "plant_sensor.png")
    real = wx.SensorCheck().fit(DATA / "tarmiya.csv")
    save(real.plot("turbidity"), "plant_sensor_real.png")


if __name__ == "__main__":
    main()
