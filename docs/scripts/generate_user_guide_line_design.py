"""Draw the figure of the guide on the choice of an array."""

from pathlib import Path

import matplotlib.pyplot as plt

import watex as wx

IMAGES = Path(__file__).parents[1] / "source/images/user_guide"


def main():
    """Compare the plans for a shallow and for a deep target."""
    figure, axes = plt.subplots(
        1, 2, figsize=(11, 3.6), layout="constrained"
    )
    for ax, top, width in zip(axes, (4, 12), (15, 10), strict=True):
        design = wx.LineDesign(
            60, 800, top=top, width=width, random_state=0
        )
        design.fit().plot(ax)
        print(design.plans_.round(2).to_string(), design.best_)
    figure.savefig(IMAGES / "line_design.png", dpi=200)


if __name__ == "__main__":
    main()
