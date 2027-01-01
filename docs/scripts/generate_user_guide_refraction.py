"""Draw the figures of the seismic refraction page.

Usage:
    python generate_user_guide_refraction.py [folder]

The field line is Sterpeto, in Italy (Penta de Peppo, 2026, CC BY 4.0,
https://doi.org/10.5281/zenodo.25449469). Give the folder that holds
SterpetoP.sgt and SterpertoERT.ohm to draw it too.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _look import dress

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"


def true_top(x):
    """Depth of the rock (m)."""
    return 9 + 3 * np.sin(2 * np.pi * np.asarray(x) / 141)


def make_models():
    """Simulate both methods over a wet clay and a hard rock."""
    plan = wx.make_refraction(48, spacing=3)
    mesh = wx.Mesh2D.from_stations(plan.stations, depth=40, cells=3)
    place = mesh.centers
    over = place["depth"] < true_top(place["x"])
    speed = np.where(over, 500 + 15 * place["depth"], 3500)
    times = wx.simulate_arrivals(plan, mesh, speed, random_state=0)
    array = wx.make_survey("dipole_dipole", n_electrodes=48, spacing=3)
    mesh = wx.Mesh2D.from_survey(array)
    place = mesh.centers
    over = place["depth"] < true_top(place["x"])
    # A zone of fractures holds water in the rock.
    wet = (np.abs(place["x"] - 95) < 9) & ~over
    rho = np.where(over, 60.0, np.where(wet, 90.0, 2500.0))
    line = wx.Ground2D(mesh, rho).simulate(array, random_state=0)
    return wx.ERT(style="sharp").fit(line), wx.SRT().fit(times)


def save(figure, name):
    """Write a figure."""
    dress(figure)
    file = IMAGES / "user_guide" / f"{name}.png"
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def draw_simulated():
    """The arrivals, the velocity, and the join with ERT."""
    ert, srt = make_models()
    print(srt.misfit_, srt.find_rock().attrs)
    figure, axes = plt.subplots(
        2, 1, figsize=(10, 8), layout="constrained"
    )
    srt.plot("arrivals", ax=axes[0], title="Simulated line")
    srt.plot(ax=axes[1], title="Simulated line")
    x = np.linspace(5, 136, 200)
    axes[1].plot(x, -true_top(x), "k--", lw=1.5, label="true rock")
    axes[1].legend(loc="lower right")
    save(figure, "refraction")
    both = wx.join_sections(ert, srt)
    print(both.log)
    print(both.summary().round(1))
    figure, axes = plt.subplots(
        2, 1, figsize=(10, 8), layout="constrained"
    )
    ert.plot(ax=axes[0], title="Simulated line")
    both.plot(ax=axes[1], title="Simulated line")
    save(figure, "refraction_and_ert")


def draw_field(folder):
    """The line of Sterpeto."""
    srt = wx.SRT().fit(folder / "SterpetoP.sgt")
    ert = wx.ERT(style="sharp").fit(folder / "SterpertoERT.ohm")
    both = wx.join_sections(ert, srt)
    print(srt.survey_, srt.misfit_)
    print(both.log)
    print(both.summary().round(1))
    figure, axes = plt.subplots(
        3, 1, figsize=(10, 12), layout="constrained"
    )
    ert.plot(ax=axes[0], title="Sterpeto")
    srt.plot(ax=axes[1], title="Sterpeto")
    both.plot(ax=axes[2], title="Sterpeto")
    save(figure, "refraction_sterpeto")


if __name__ == "__main__":
    draw_simulated()
    if len(sys.argv) > 1:
        draw_field(Path(sys.argv[1]))
