"""Draw the figures of the page about statistics and data quality."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / "user_guide" / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def make_line():
    """A line with a bad electrode, 12 wrong readings and reciprocals.

    The ground has a layer of 5 m and a conductive body. Every reading
    has an error of 3 percent.
    """
    plan = wx.make_survey("dipole_dipole", n_electrodes=30)
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(800)
    rho[mesh.box(depth=(0, 5))] = 80
    rho[mesh.box(x=(60, 85), depth=(5, 60))] = 40
    table = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)
    table = table.to_frame()[[*"abmn", "resistance"]]
    rng = np.random.default_rng(3)
    turned = table.sample(100, random_state=1)
    turned[[*"abmn"]] = turned[[*"mnab"]].to_numpy()
    turned["resistance"] *= rng.lognormal(0, 0.03, 100)
    table = pd.concat([table, turned], ignore_index=True)
    bad = (table[[*"abmn"]] == 105).any(axis=1)
    table.loc[bad, "resistance"] *= rng.lognormal(0, 0.4, bad.sum())
    wrong = rng.choice(len(table), 12, replace=False)
    table.loc[wrong, "resistance"] *= 3
    return wx.read_ert(table)


def two(size=(14, 4.8)):
    """Return a figure with two places, side by side."""
    return plt.subplots(1, 2, figsize=size, layout="constrained")


def draw_score(stats):
    """The score of the line, with its reasons."""
    figure, ax = plt.subplots(figsize=(9, 4.4), layout="constrained")
    stats.plot("score", ax)
    save(figure, "statistics_score.png")


def draw_errors(stats):
    """Where the bad readings are, and which electrode made them."""
    figure, axes = two()
    stats.plot("suspects", axes[0])
    stats.plot("electrode_plot", axes[1])
    save(figure, "statistics_suspects_and_electrodes.png")


def draw_reciprocals(stats, corrected):
    """The pairs, and the error when the bad ones are rejected."""
    figure, axes = two()
    stats.plot("repeat_plot", axes[0])
    corrected.plot("error_plot", axes[1])
    save(figure, "statistics_reciprocals.png")


def draw_values(stats):
    """The values of the line, together and at each depth."""
    figure, axes = two()
    stats.plot("histogram", axes[0])
    stats.plot("boxes", axes[1])
    save(figure, "statistics_values.png")


def draw_space(stats):
    """The variogram and the map of the quality."""
    figure, axes = two()
    stats.plot("variogram_plot", axes[0])
    stats.plot("quality_map", axes[1])
    save(figure, "statistics_space.png")


def draw_changes(stats):
    """The data before and after the bad readings are rejected."""
    figure, axes = two((13, 4.6))
    stats.plot("before_after", axes)
    save(figure, "statistics_before_and_after.png")


def draw_frequencies():
    """A line at several frequencies, with noise at 50 Hz."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=20)
    mesh = wx.Mesh2D.from_survey(plan)
    ground = wx.SpectralGround2D(mesh, 100, 0.1, 1.0, 0.5)
    band = [0.1, 0.5, 2, 10, 50, 200]
    line = ground.simulate(plan, band, random_state=0)
    noise = np.random.default_rng(0).normal(0, 6, len(line))
    spoiled = line.surveys[4]
    line.surveys[4] = spoiled.with_data(
        phase=spoiled.data["phase"] + noise
    )
    stats = wx.DataStatistics().fit(line)
    figure, axes = plt.subplots(
        1, 3, figsize=(16, 4.6), layout="constrained"
    )
    stats.plot("frequency_plot", axes[0])
    stats.plot("component_plot", axes[1:])
    save(figure, "statistics_frequencies.png")


if __name__ == "__main__":
    work = wx.DataProcessor().fit(make_line())
    first = wx.DataStatistics().fit(work)
    draw_score(first)
    draw_errors(first)
    draw_values(first)
    draw_space(first)
    electrodes = first.table("electrodes")
    x = electrodes["x"][electrodes["check"]]
    poles = work.table_[[*"abmn"]]
    work.apply(
        "reject", rows=np.flatnonzero(poles.isin([*x]).any(axis=1))
    )
    found = wx.DataStatistics().fit(work).table("outliers")
    work.apply("reject", rows=found.index)
    last = wx.DataStatistics().fit(work)
    draw_reciprocals(first, last)
    draw_changes(last)
    draw_frequencies()
