from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ...api.typing import NDArray
from ...exceptions import ValidationError
from ...forward import cole_cole
from ...plotting import MARK, data_color, fit_log_axis, new_axes, tidy
from ..ert._plot import VIEWS as ERT_VIEWS
from ..ert._plot import View
from ..ip._ore import ORE_VIEWS

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ._section import SIP

_PHASE = "Minus phase (mrad)"
_COLE = {
    "chargeability": ("Chargeability (0 to 1)", True),
    "relaxation_time": ("Relaxation time (s)", True),
    "frequency_exponent": ("Frequency exponent", False),
}
#: Kinds of relaxation, and their colors on the section.
KINDS = (
    ("unknown", "Not known", "#dfe5ea"),
    ("short", "Short time", "#4c9ed9"),
    ("middle", "Middle", "#8d7bb8"),
    ("long", "Long time", "#f2a33a"),
)


def _kinds(sip: SIP) -> NDArray:
    table = sip.section_
    if "relaxation" not in table:
        raise ValidationError(
            "There are not enough frequencies for a relaxation time. "
            "See fit_log_."
        )
    names = [kind[0] for kind in KINDS]
    return table["relaxation"].map(names.index).to_numpy(float)


def _known(sip: SIP, name: str) -> NDArray:
    table = sip.section_
    if name not in table or not table["known"].any():
        raise ValidationError(
            "The relaxation time is not known in any block, so there "
            "is nothing to draw. See fit_log_."
        )
    return table[name].where(table["known"]).to_numpy()


def views(sip: SIP, frequency: float | None) -> dict[str, View]:
    """Return the views, with the phases at one frequency."""
    if frequency is None:
        measured = -np.median(sip.spectral_survey_.phase, axis=1)
        calculated = -np.median(sip.phase_predicted_, axis=1)
        ground = -sip.section_["phase"].to_numpy()
        text = "all frequencies"
    else:
        i = sip.spectral_survey_.nearest(frequency)
        measured = -sip.spectral_survey_.phase[:, i]
        calculated = -sip.phase_predicted_[:, i]
        ground = -sip.phases_.iloc[:, i].to_numpy()
        text = f"{sip.frequency_[i]:.3g} Hz"
    out = dict(ERT_VIEWS)
    out["measured_resistivity"] = out.pop("measured")
    out["calculated_resistivity"] = out.pop("calculated")
    misfit = f"misfit = {sip.phase_misfit_:.2g} mrad"
    return {
        "measured": View(
            _PHASE,
            lambda sip: measured,
            lambda sip: f"Measured apparent phase, {text}",
            log=False,
        ),
        "calculated": View(
            _PHASE,
            lambda sip: calculated,
            lambda sip: f"Calculated apparent phase, {text}",
            log=False,
        ),
        "phase": View(
            _PHASE,
            lambda sip: ground,
            lambda sip: f"Phase, {text}, {misfit}",
            blocks=True,
            log=False,
        ),
        "normalized": View(
            "Quadrature conductivity (mS/m)",
            lambda sip: sip.section_["normalized"],
            lambda sip: "Polarization divided by the resistivity",
            blocks=True,
        ),
        "relaxation": View(
            "Kinds of relaxation",
            _kinds,
            lambda sip: (
                "Relaxation time, short or long compared with "
                f"{sip.relaxation_middle_:.2g} s"
            ),
            blocks=True,
            log=False,
            levels=lambda sip: np.array([0.5, 1.5, 2.5]),
            classes=tuple(kind[1:] for kind in KINDS),
        ),
        **{
            name: View(
                label,
                lambda sip, name=name: _known(sip, name),
                lambda sip, label=label: (
                    f"{label.split(' (')[0]}, where it is known "
                    f"({sip.known_:.0%} of the blocks)"
                ),
                blocks=True,
                log=log,
                points=True,
            )
            for name, (label, log) in _COLE.items()
        },
        **ORE_VIEWS,
        **out,
    }


ALL = ("measured", "calculated", "phase")


def plot_spectrum(
    sip: SIP, x: float, depth: float, ax: Axes | None
) -> Axes:
    """Draw the phase of a block, and its Cole-Cole model."""
    table = sip.spectrum(x, depth)
    ax = new_axes(ax, (8, 5))
    f = table["frequency"].to_numpy()
    ax.plot(
        f,
        -table["phase"],
        color=data_color(),
        linestyle="none",
        marker="o",
        markersize=6,
        label="Section",
    )
    away = np.hypot(
        sip.section_["x"] - x, sip.section_["depth"] - depth
    )
    row = sip.section_.loc[away.idxmin()]
    if "known" in row and row["known"]:
        fine = np.geomspace(f.min(), f.max(), 200)
        rho = cole_cole(
            fine,
            1.0,
            row["chargeability"],
            row["relaxation_time"],
            row["frequency_exponent"],
        )
        ax.plot(
            fine,
            -1000 * np.angle(rho),
            color=MARK,
            linewidth=2,
            label=f"Cole-Cole, {row['relaxation_time']:.2g} s",
        )
    fit_log_axis(ax.xaxis, f)
    # Zero is always seen, and no point is on the edge.
    drawn = np.concatenate([line.get_ydata() for line in ax.lines])
    ax.set_ylim(1.15 * min(0, drawn.min()), 1.15 * max(0, drawn.max()))
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel(_PHASE)
    title = f"Spectrum at {x:g} m, {depth:g} m deep"
    return tidy(ax, title, below=-0.26, full=True)
