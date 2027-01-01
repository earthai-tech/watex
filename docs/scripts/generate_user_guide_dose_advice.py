"""Draw the figures of the page about the advice of a dose."""

from pathlib import Path

import matplotlib.pyplot as plt

import watex as wx

IMAGES = Path(__file__).parents[1] / "source/images/user_guide"


def save(ax, name):
    """Save a figure where the page looks for it."""
    ax.figure.savefig(IMAGES / name, dpi=150, bbox_inches="tight")
    plt.close(ax.figure)


def main():
    """Draw the curve, and the advice on later tests."""
    jars = wx.JarTest(goal=5).fit(wx.simulate_plant(365).jars)
    save(wx.DoseCurve().fit(jars).plot(), "dose_curve.png")
    save(wx.DoseAdvisor().fit(jars).plot(), "dose_advice.png")


if __name__ == "__main__":
    main()
