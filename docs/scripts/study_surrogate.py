"""Learn a slow simulator, and explain a measurement with it.

Usage:
    python study_surrogate.py [curve.csv] [--error 0.03]

Change `simulate` and `LIMITS` for your own program. The file needs
one column, "measured", in the order of the results of `simulate`.
The results go to a new folder, "surrogate_results". Without a file,
a simulated sounding is used.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import watex as wx
from watex.forward import LayeredEarth

AB2 = np.geomspace(2, 150, 14)
LIMITS = {
    "top": (50, 500),
    "clay": (5, 100),
    "rock": (300, 5000),
    "h1": (1, 10),
    "h2": (3, 40),
}


def simulate(top, clay, rock, h1, h2):
    """Three layers: replace this by a call to your program."""
    ground = LayeredEarth([top, clay, rock], [h1, h2])
    return ground.response(AB2)


def example():
    """A sounding with an error of 3%."""
    noise = np.random.default_rng(1).normal(0, 0.03, len(AB2))
    return simulate(150, 20, 2000, 3, 12) * np.exp(noise)


def draw_check(copy, path):
    """Compare the copy with simulations that it did not learn."""
    rng = np.random.default_rng(1)
    cases = pd.DataFrame(
        {k: rng.uniform(*ends, 30) for k, ends in LIMITS.items()}
    )
    real = [simulate(**case) for case in cases.to_dict("records")]
    figure, ax = plt.subplots(figsize=(5, 4.5), layout="constrained")
    ax.plot(np.ravel(real), copy.predict(cases).ravel(), ".")
    ends = [np.min(real), np.max(real)]
    ax.plot(ends, ends, color="black", lw=0.8)
    ax.set_xlabel("Simulator")
    ax.set_ylabel("Copy")
    figure.savefig(path, dpi=200)
    plt.close(figure)


def draw_samples(samples, path):
    """Draw the values of each parameter that explain the data."""
    figure, axes = plt.subplots(
        1,
        len(LIMITS),
        figsize=(2.6 * len(LIMITS), 2.8),
        layout="constrained",
    )
    for ax, name in zip(np.atleast_1d(axes), LIMITS, strict=True):
        ax.hist(samples[name], bins=30, color="#1b9fd4")
        ax.set_xlim(LIMITS[name])
        ax.set_yticks([])
        ax.set_xlabel(name)
    figure.savefig(path, dpi=200)
    plt.close(figure)


def draw_fit(copy, measured, samples, path):
    """Draw the data, and the results of 50 answers."""
    curves = copy.predict(samples.sample(50, random_state=0))
    figure, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    ax.plot(curves.T, color="#1b9fd4", lw=0.6, alpha=0.5)
    ax.plot(measured, "o", color="#b85505", label="Measured")
    if (measured > 0).all():
        ax.set_yscale("log")
    ax.set_xlabel("Number of the measurement")
    ax.legend()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def main():
    """Learn, check, then explain the measurement."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("curve", nargs="?")
    parser.add_argument("--error", type=float, default=0.03)
    parser.add_argument("--simulations", type=int, default=200)
    given = parser.parse_args()
    results = Path("surrogate_results")
    results.mkdir(exist_ok=True)
    if given.curve is None:
        measured = example()
    else:
        measured = pd.read_csv(given.curve)["measured"].to_numpy()

    copy = wx.Surrogate(
        LIMITS,
        n_simulations=given.simulations,
        n_jobs=-1,
        random_state=0,
    ).fit(simulate)
    print(f"Error of the copy: {copy.error_:.3g}")
    draw_check(copy, results / "check.png")

    found = copy.match(measured, error=given.error)
    print(found.to_string(float_format="{:.4g}".format))
    print(f"Misfit: {found.attrs['misfit']:.2f} (1 is good)")
    samples = found.attrs["samples"]
    found.to_csv(results / "answer.csv")
    samples.to_csv(results / "samples.csv", index=False)
    draw_samples(samples, results / "samples.png")
    draw_fit(copy, measured, samples, results / "fit.png")


if __name__ == "__main__":
    main()
