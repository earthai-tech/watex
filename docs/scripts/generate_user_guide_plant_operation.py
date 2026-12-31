"""Draw the figures of the pages about the use of the advice."""

from pathlib import Path

import matplotlib.pyplot as plt

import watex as wx

IMAGES = Path(__file__).parents[1] / "source/images/user_guide"


def save(ax, name):
    """Save a figure where the page looks for it."""
    ax.figure.savefig(IMAGES / name, dpi=150, bbox_inches="tight")
    plt.close(ax.figure)


def main():
    """Draw the review of an advice, and the forecast of a flood."""
    plant = wx.simulate_plant(365, faults=False)
    old = plant.jars["date"] < "2026-11-01"
    advisor = wx.DoseAdvisor(features=["ph"]).fit(plant.jars[old])
    later = plant.records[plant.records["date"] >= "2026-11-01"]
    review = wx.AdviceReview()
    review.fit(advisor.advise(later), later, plant.jars[~old])
    save(review.plot(), "advice_review.png")
    forecast = wx.TurbidityForecast("4h").fit(plant.records)
    save(forecast.plot(), "flood_forecast.png")


if __name__ == "__main__":
    main()
