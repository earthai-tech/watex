"""Find what a band of frequencies says about the relaxation time.

Usage:
    python study_sip_bands.py [--error MRAD]

Each spectrum has one peak, as in the model of Cole and Cole, with a
random time, strength and width. The table says how often the time is
known, how often only its side is known, and how often this side is
right.
"""

import argparse

import numpy as np

from watex.forward import cole_cole
from watex.geophysics.sip._cells import fit_cells

BANDS = {
    "0.16 to 0.9 Hz": np.array([0.156, 0.406, 0.656, 0.906]),
    "0.1 to 10 Hz": np.geomspace(0.1, 10, 7),
    "0.01 to 10 Hz": np.geomspace(0.01, 10, 7),
    "0.1 to 100 Hz": np.geomspace(0.1, 100, 10),
}


def study(frequency, error, count=600, seed=0):
    """Return the three parts for one band."""
    draw = np.random.default_rng(seed)
    middle = 1 / (2 * np.pi * np.sqrt(frequency[0] * frequency[-1]))
    away = draw.uniform(-1.3, 1.3, count)
    m = draw.uniform(0.05, 0.3, count)
    c = draw.uniform(0.25, 0.6, count)
    rho = cole_cole(frequency[:, None], 1.0, m, middle * 10**away, c)
    phase = 1000 * np.angle(rho).T
    usual = np.hypot(error, 0.03 * np.abs(phase))
    noise = usual * draw.normal(size=phase.shape)
    found = fit_cells(frequency, phase + noise, usual)
    short, long = found["high"] < middle, found["low"] > middle
    told = short | long
    right = (long == (away > 0))[told].mean()
    return found["known"].mean(), told.mean(), right


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--error", type=float, default=1.5)
    options = parser.parse_args()
    print(f"{'':16} {'known':>8} {'side':>8} {'right':>8}")
    for name, frequency in BANDS.items():
        parts = study(frequency, options.error)
        print(f"{name:16}", *(f"{part:8.0%}" for part in parts))
