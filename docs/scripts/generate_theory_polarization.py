"""Draw the figure of the theory page about polarization."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _look import dress

IMAGES = Path(__file__).parents[1] / "source" / "images"
BLUE, ORANGE, GREEN = "#15458f", "#d9670a", "#3f8f5b"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def phase(frequency, time, exponent, m=0.1):
    """Return minus the phase of a Cole-Cole spectrum (mrad)."""
    slow = (2j * np.pi * frequency * time) ** exponent
    return -1000 * np.angle(1 - m * (1 - 1 / (1 + slow)))


def make_spectra():
    """Change the relaxation time, then the exponent."""
    frequency = np.logspace(-3, 4, 200)
    colors = (BLUE, ORANGE, GREEN)
    figure, axes = plt.subplots(
        1, 2, figsize=(10, 4), sharey=True, layout="constrained"
    )
    for time, color in zip((10, 0.1, 0.001), colors, strict=True):
        curve = phase(frequency, time, 0.5)
        axes[0].plot(frequency, curve, color=color, label=f"{time} s")
    for exponent, color in zip((0.25, 0.5, 0.75), colors, strict=True):
        curve = phase(frequency, 0.1, exponent)
        axes[1].plot(frequency, curve, color=color, label=exponent)
    axes[0].axvspan(0.1, 1, color="0.92")
    titles = ("Relaxation time", "Frequency exponent")
    for ax, title in zip(axes, titles, strict=True):
        ax.set(xscale="log", xlabel="Frequency (Hz)")
        ax.grid(color="0.93")
        ax.legend(title=title, frameon=False)
    axes[0].set_ylabel("Minus phase (mrad)")
    save(figure, "theory/cole_cole_phase.png")


if __name__ == "__main__":
    make_spectra()
