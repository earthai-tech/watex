"""What a polarized section says about ore."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ...compat.sklearn import POSITIVE, check_params
from ..ert._plot import View, _visible

if TYPE_CHECKING:
    from ..ert import ERT

#: Kinds of ground, and their colors on the section.
KINDS = (
    ("background", "Background", "#dfe5ea"),
    ("conductive", "Conductive", "#4c9ed9"),
    ("polarized", "Polarized", "#f2a33a"),
    ("both", "Conductive and polarized", "#b3262e"),
)
#: A body differs this much from the middle of the section: times more
#: polarized, and times less resistive.
_POLARIZED, _CONDUCTIVE = 2.0, 4.0
#: Chargeability of a rock for a volume of metal grains.
_GRAINS = 4.5


class OreIndicators:
    """The indicators of ore of a fitted section."""

    def ore_indicators(
        self,
        *,
        background: float | None = None,
        polarized: float | None = None,
        conductive: float | None = None,
    ) -> pd.DataFrame:
        """Compare each block with the ground without ore.

        Disseminated ore is polarized, and its resistivity can be high
        or low. Massive ore is polarized and conductive, but graphite
        and clay are too. So the two properties stay apart here:
        ``kind`` says which one a block has. ``plot("ore")`` draws the
        kinds with the same limits.

        Parameters
        ----------
        background : float, optional
            Polarization of the rock without ore: chargeability (mV/V)
            or size of the phase (mrad). By default, the middle value
            of the zone that is drawn.
        polarized : float, optional
            Least polarization of a target, in the same unit. By
            default, twice the background.
        conductive : float, optional
            Highest resistivity of a conductor (ohm.m). By default, a
            quarter of the middle value of the zone that is drawn.

        Returns
        -------
        DataFrame
            One row for each block, as ``section_``: ``x``, ``depth``,
            ``elevation``, ``resistivity`` and ``coverage``; ``times``,
            the polarization over that of the background;
            ``metal_factor``, 1000 times the polarization over the
            resistivity; ``kind``, one of ``"background"``,
            ``"conductive"``, ``"polarized"`` and ``"both"``. With a
            chargeability, ``sulfide_percent`` is the volume of metal
            grains that would explain what is above the background,
            as in [1]_.
            ``frame.attrs["limits"]`` has the three limits.

        Notes
        -----
        The metal factor is high on every conductor, also without ore,
        and low on resistive ore. Use it only beside the two others.
        The volume of grains is no grade: pyrite counts as much as
        chalcopyrite, and clay counts too.

        References
        ----------
        .. [1] Revil A. et al. (2022). Induced polarization as a tool
           to assess mineral deposits: a review. Minerals 12, 571.
           https://doi.org/10.3390/min12050571
        """
        self._check_fitted()
        check_params(
            {
                "background": [*POSITIVE, None],
                "polarized": [*POSITIVE, None],
                "conductive": [*POSITIVE, None],
            },
            {
                "background": background,
                "polarized": polarized,
                "conductive": conductive,
            },
        )
        # A figure uses the same choice, also after another fit.
        self._ore_limits = {
            "background": background,
            "polarized": polarized,
            "conductive": conductive,
        }
        table = self.section_
        name = getattr(self, "ip_", "phase")
        size = np.abs(table[name].to_numpy(dtype=float))
        rho = table["resistivity"].to_numpy(dtype=float)
        shown = _visible(self)
        if background is None:
            background = float(np.median(size[shown]))
        if polarized is None:
            polarized = _POLARIZED * background
        if conductive is None:
            conductive = float(np.median(rho[shown])) / _CONDUCTIVE
        columns = ["x", "depth", "elevation", "resistivity"]
        out = table[[*columns, "coverage"]].copy()
        out["times"] = size / background
        out["metal_factor"] = 1000 * size / rho
        if name == "chargeability":
            extra = np.clip(size - background, 0, None) / 1000
            out["sulfide_percent"] = 100 * extra / _GRAINS
        code = (rho < conductive) + 2 * (size > polarized)
        out["kind"] = np.array([k[0] for k in KINDS])[code]
        out.attrs["limits"] = {
            "background": background,
            "polarized": polarized,
            "conductive": conductive,
        }
        return out


def _ore(model: Any) -> pd.DataFrame:
    """Return the indicators, with the limits that were chosen last."""
    return model.ore_indicators(**getattr(model, "_ore_limits", {}))


def _codes(model: ERT) -> np.ndarray:
    names = [kind[0] for kind in KINDS]
    return _ore(model)["kind"].map(names.index).to_numpy(float)


def _headline(model: ERT) -> str:
    limits = _ore(model).attrs["limits"]
    unit = (
        "mV/V"
        if getattr(model, "ip_", "phase") == "chargeability"
        else "mrad"
    )
    return (
        f"Polarized over {limits['polarized']:.3g} {unit}, conductive "
        f"under {limits['conductive']:.3g} ohm.m"
    )


ORE_VIEWS = {
    "ore": View(
        "Kinds of ground",
        _codes,
        _headline,
        blocks=True,
        log=False,
        levels=lambda model: np.array([0.5, 1.5, 2.5]),
        classes=tuple(kind[1:] for kind in KINDS),
    ),
    "metal_factor": View(
        "Metal factor",
        lambda model: _ore(model)["metal_factor"],
        lambda model: "Metal factor, high on every conductor",
        blocks=True,
    ),
}
