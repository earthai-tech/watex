from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ...api.typing import ArrayLike, NDArray
from ..ert._plot import VIEWS as ERT_VIEWS
from ..ert._plot import View
from ._ore import ORE_VIEWS

if TYPE_CHECKING:
    from ._section import IP

_LABELS = {
    "chargeability": "Chargeability (mV/V)",
    "phase": "Minus phase (mrad)",
}


def _shown(ip: IP, values: ArrayLike) -> NDArray:
    """Return values that increase with the polarization."""
    values = np.asarray(values, dtype=float)
    return -values if ip.ip_ == "phase" else values


def _headline(ip: IP) -> str:
    unit = "mrad" if ip.ip_ == "phase" else "mV/V"
    name = ip.ip_.capitalize()
    return f"{name}, misfit = {ip.ip_misfit_:.2g} {unit}"


def _misfit_levels(ip: IP) -> NDArray:
    size = max(float(ip.ip_misfit_), 1e-3)
    steps = np.array([1, 2, 3, 5, 10])
    return size * np.concatenate([-steps[::-1], steps])


def _end(label: str, name: str, text: str) -> View:
    return View(
        label,
        lambda ip: (ip._explored(), _shown(ip, ip.section_[name]))[1],
        lambda ip: text,
        blocks=True,
        log=False,
    )


def views(ip: IP) -> dict[str, View]:
    """Return the views of the resistivity and of what was measured.

    ``"measured"`` and ``"calculated"`` are those of the
    polarization, so the resistivity has longer names.
    """
    label = _LABELS[ip.ip_]
    out = dict(ERT_VIEWS)
    out["measured_resistivity"] = out.pop("measured")
    out["calculated_resistivity"] = out.pop("calculated")
    return {
        "measured": View(
            label,
            lambda ip: _shown(ip, ip.survey_.data[ip.ip_]),
            lambda ip: f"Measured apparent {ip.ip_}",
            log=False,
        ),
        "calculated": View(
            label,
            lambda ip: _shown(ip, ip.ip_predicted_),
            lambda ip: f"Calculated apparent {ip.ip_}",
            log=False,
        ),
        "ip": View(
            label,
            lambda ip: _shown(ip, ip.section_[ip.ip_]),
            _headline,
            blocks=True,
            log=False,
        ),
        **{
            name: _end(label, name, text)
            for name, text in (
                ("ip_low", "Low end (5%)"),
                ("ip_median", "Middle of the likely sections"),
                ("ip_high", "High end (95%)"),
            )
        },
        "normalized": View(
            "Normalized polarization (mS/m)",
            lambda ip: ip.section_["normalized"],
            lambda ip: "Polarization divided by the resistivity",
            blocks=True,
        ),
        "ip_misfit": View(
            f"Difference, {label}",
            lambda ip: _shown(
                ip, ip.survey_.data[ip.ip_] - ip.ip_predicted_
            ),
            lambda ip: f"Measured minus calculated {ip.ip_}",
            levels=_misfit_levels,
            points=True,
        ),
        **ORE_VIEWS,
        **out,
    }


ALL = ("measured", "calculated", "ip")
