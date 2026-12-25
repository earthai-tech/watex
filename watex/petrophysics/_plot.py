from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from ..api.typing import NDArray
from ..plotting import (
    MARK,
    data_color,
    fit_log_axis,
    new_axes,
    points_style,
    tidy,
)
from ..utils.validation import check_option

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_POINTS = {
    "linestyle": "none",
    "marker": "o",
    "markersize": 6,
}


def plot_spectrum(model: Any, ax: Axes | None, kind: str) -> Axes:
    """Draw the phase or the amplitude against the frequency."""
    check_option(kind, ("phase", "amplitude"), "kind")
    ax = new_axes(ax, (8, 5))
    data = model.data_
    f = data["frequency"].to_numpy()
    fine = np.geomspace(f.min(), f.max(), 200)
    curve = model.predict(fine)
    # Drawn upwards, as is usual for the phase of a rock.
    phase = kind == "phase"
    seen = -data["phase"] if phase else data["amplitude"]
    line = -np.angle(curve) * 1e3 if phase else np.abs(curve)
    ax.plot(
        f,
        seen,
        label="Measured",
        **points_style({**_POINTS, "color": data_color()}),
    )
    ax.plot(fine, line, color=MARK, linewidth=2, label="Model")
    fit_log_axis(ax.xaxis, f)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel(
        "Minus phase (mrad)" if phase else "Resistivity (ohm.m)"
    )
    return tidy(ax, model._kind, below=-0.26, full=True)


def plot_distribution(model: Any, ax: Axes | None) -> Axes:
    """Draw the chargeability of each relaxation time."""
    ax = new_axes(ax, (8, 5))
    table = model.distribution_
    times = table["relaxation_time"].to_numpy()
    parts = 100 * table["chargeability"].to_numpy()
    ax.fill_between(
        times, parts, color=data_color(), alpha=0.2, linewidth=0
    )
    ax.plot(
        times,
        parts,
        color=data_color(),
        linewidth=2,
        label="Distribution",
    )
    ax.axvline(
        model.mean_relaxation_time_,
        color=MARK,
        linewidth=2,
        label=f"Mean, {model.mean_relaxation_time_:.2g} s",
    )
    fit_log_axis(ax.xaxis, times)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Relaxation time (s)")
    ax.set_ylabel("Chargeability of each term (%)")
    return tidy(ax, model._kind, below=-0.26, full=True)


def plot_decay(model: Any, ax: Axes | None) -> Axes:
    """Draw a decay curve and its model."""
    ax = new_axes(ax, (8, 5))
    time, curve = model.data_.to_numpy().T
    fine = np.geomspace(time[0], time[-1], 200)
    ax.plot(
        time,
        curve,
        label="Measured",
        **points_style({**_POINTS, "color": data_color()}),
    )
    ax.plot(
        fine,
        model.predict(fine),
        color=MARK,
        linewidth=2,
        label="Model",
    )
    ax.set_xlabel("Time")
    ax.set_ylabel("Chargeability")
    return tidy(ax, model._kind, below=-0.26, full=True)


def plot_samples(model: Any, found: NDArray, ax: Axes | None) -> Axes:
    """Compare predicted and measured resistivity."""
    ax = new_axes(ax, (6, 6))
    seen = model.data_["resistivity"].to_numpy()
    both = np.r_[seen, found]
    ends = [both.min(), both.max()]
    ax.plot(ends, ends, color=MARK, linewidth=2, label="Equal")
    ax.plot(
        seen,
        found,
        label="Samples",
        **points_style({**_POINTS, "color": data_color()}),
    )
    for axis in (ax.xaxis, ax.yaxis):
        fit_log_axis(axis, both)
    ax.set_xlabel("Measured resistivity (ohm.m)")
    ax.set_ylabel("Resistivity of the model (ohm.m)")
    return tidy(ax, model._kind, below=-0.24, full=True)
