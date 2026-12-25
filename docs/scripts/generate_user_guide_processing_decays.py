"""Draw the figure of the page about the decay curves."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _look import dress

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"
WIDTH = np.array([20.0, 20, 20, 40, 40, 40, 80, 80, 80, 160, 160, 160])
END = 20 + np.cumsum(WIDTH)


def measure():
    """A polarized body, with the whole decay of each measurement."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=32, spacing=5)
    mesh = wx.Mesh2D.from_survey(plan)
    rho, m = mesh.fill(300), mesh.fill(6)
    body = mesh.box(x=(60, 90), depth=(4, 16))
    rho[body], m[body] = 120, 50
    ground = wx.Ground2D(mesh, rho, chargeability=m)
    line = ground.simulate(plan, random_state=0).to_frame()

    middle = END - WIDTH / 2
    shape = middle**-0.4
    shape /= np.average(shape, weights=WIDTH)
    curves = np.outer(line["chargeability"], shape)
    # The cables add a voltage that dies in a few tens of ms.
    random = np.random.default_rng(1)
    cables = 600 * random.random((len(line), 1))
    ground = curves.copy()
    curves += cables * np.exp(-middle / 12)
    curves += 0.15 * random.normal(size=curves.shape)
    # Poor contacts: 15 curves have a strong noise.
    poor = random.choice(len(line), 15, replace=False)
    curves[poor] += 25 * random.normal(size=(15, len(WIDTH)))
    line["chargeability"] = np.average(curves, axis=1, weights=WIDTH)
    for start, end, values in zip(
        END - WIDTH, END, curves.T, strict=True
    ):
        line[f"decay_{start:g}_{end:g}"] = values
    return line, ground


if __name__ == "__main__":
    line, curves = measure()

    def compare(one, first):
        """Return the true and the found values, over the same time."""
        late = END - WIDTH >= first
        true = np.average(curves[:, late], axis=1, weights=WIDTH[late])
        table = one.table_
        use = table["use"].to_numpy()
        return true[use], table["chargeability"].to_numpy()[use]

    raw = wx.DataProcessor().fit(line)
    clean = wx.DataProcessor().fit(line).apply("decay_shape")
    late = wx.DataProcessor().fit(line).apply("decay_shape")
    late.apply("decay_window", start=80)
    for one, first in ((raw, 0), (clean, 0), (late, 80)):
        true, found = compare(one, first)
        gap = np.abs(found - true)
        print(len(gap), np.median(gap).round(2), gap.max().round(1))
    print(late.history_["note"].tolist())
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    stats = wx.DataStatistics().fit(clean)
    stats.plot("decays", [axes[0]], relative=False)
    limits = [0, 48]
    axes[1].plot(limits, limits, color="0.6")
    for one, first, color, text in (
        (raw, 0, "#d1495b", "As measured, all the windows"),
        (late, 80, "#1f77b4", "Poor curves rejected, from 80 ms"),
    ):
        axes[1].plot(
            *compare(one, first),
            "o",
            color=color,
            markersize=3.5,
            label=text,
        )
    axes[1].set_xlabel("True value over the same windows (mV/V)")
    axes[1].set_ylabel("Calculated from the windows (mV/V)")
    axes[1].legend(frameon=False)
    file = IMAGES / "user_guide" / "processing_decays.png"
    dress(figure)
    figure.savefig(file, dpi=130, bbox_inches="tight")
    plt.close(figure)
