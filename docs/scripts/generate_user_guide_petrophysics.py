"""Draw the figure of the page about petrophysics."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from watex.petrophysics import ArchieModel, ColeCole

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / name
    file.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def make_models():
    """Archie's law on samples, and a Cole-Cole spectrum."""
    porosity = [0.08, 0.12, 0.16, 0.20, 0.25, 0.30]
    resistivity = [2446, 1100, 640, 384, 299, 206]
    frequency = np.logspace(-2, 3, 16)
    relaxation = 1 / (1 + (2j * np.pi * frequency * 0.5) ** 0.45)
    spectrum = 80 * (1 - 0.15 * (1 - relaxation))
    figure, axes = plt.subplots(
        1, 2, figsize=(11, 4.4), layout="constrained"
    )
    ArchieModel().fit(porosity, resistivity, 20).plot(axes[0])
    ColeCole().fit(frequency, spectrum).plot(axes[1])
    save(figure, "user_guide/petrophysics_archie_cole_cole.png")


if __name__ == "__main__":
    make_models()
