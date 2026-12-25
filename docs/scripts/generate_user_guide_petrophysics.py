"""Draw the figure of the page about petrophysics."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _look import dress

from watex.petrophysics import (
    ArchieModel,
    ColeCole,
    DebyeDecomposition,
    DoubleColeCole,
    HavriliakNegami,
    WaxmanSmitsModel,
)

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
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


POROSITY = np.array([0.10, 0.13, 0.16, 0.19, 0.22, 0.26, 0.30])
CLAY = np.array([0.8, 0.1, 1.2, 0.4, 0.9, 0.2, 0.6])
RESISTIVITY = np.array([974, 880, 328, 330, 218, 231, 132])


def make_clay():
    """Two laws on samples with clay, and what the clay hides."""
    simple = ArchieModel().fit(POROSITY, RESISTIVITY, 20)
    full = WaxmanSmitsModel().fit(POROSITY, RESISTIVITY, 20, CLAY)
    clean = ArchieModel().fit(POROSITY, 20 * POROSITY**-1.9, 20)
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(11, 4.4), layout="constrained"
    )
    ends = [100, 1500]
    left.plot(ends, ends, color="0.4")
    left.plot(
        RESISTIVITY,
        simple.predict(POROSITY, 20),
        "s",
        color="#f7931e",
        label="Archie",
    )
    left.plot(
        RESISTIVITY,
        full.predict(POROSITY, 20, CLAY),
        "o",
        color="#15458f",
        label="Waxman-Smits",
    )
    left.set(
        xscale="log",
        yscale="log",
        xlabel="Measured (ohm.m)",
        ylabel="Calculated (ohm.m)",
    )
    left.legend()
    clay = np.linspace(0, 2, 30)
    seen = clean.porosity(full.predict(0.15, 20, clay), 20)
    right.plot(clay, 100 * seen, color="#f7931e", label="Read")
    right.axhline(15, color="black", linestyle="--", label="True")
    right.set(
        xlabel="Cation exchange",
        ylabel="Porosity (%)",
        ylim=(0, 30),
    )
    right.legend()
    save(figure, "user_guide/petrophysics_clay.png")


def make_two_peaks():
    """Three models and a decomposition of the same spectrum."""
    frequency = np.logspace(-2, 3, 26)
    slow = 1 - 1 / (1 + (2j * np.pi * frequency * 2) ** 0.6)
    fast = 1 - 1 / (1 + (2j * np.pi * frequency * 0.002) ** 0.6)
    spectrum = 80 * (1 - 0.12 * slow - 0.08 * fast)
    rng = np.random.default_rng(0)
    spectrum = spectrum * np.exp(1j * rng.normal(0, 0.0005, 26))
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(11, 4.4), layout="constrained"
    )
    left.semilogx(
        frequency, -1000 * np.angle(spectrum), "o", color="black"
    )
    fine = np.logspace(-2, 3, 200)
    for kind, color in (
        (ColeCole, "#f7931e"),
        (HavriliakNegami, "#cc79a7"),
        (DoubleColeCole, "#15458f"),
    ):
        curve = kind().fit(frequency, spectrum).predict(fine)
        left.semilogx(
            fine,
            -1000 * np.angle(curve),
            color=color,
            label=kind.__name__,
        )
    left.set(xlabel="Frequency (Hz)", ylabel="Minus the phase (mrad)")
    left.legend()
    DebyeDecomposition().fit(frequency, spectrum).plot(right)
    save(figure, "user_guide/petrophysics_two_peaks.png")


if __name__ == "__main__":
    make_models()
    make_clay()
    make_two_peaks()
