from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.utils import check_random_state

from ..api.docs import SHARED_DOCS
from ..api.typing import ArrayLike, NDArray
from ..compat.sklearn import NOT_NEGATIVE, SEED, validate_params
from ..decorators import with_docs
from ..exceptions import ValidationError
from ..mesh import Mesh2D
from ..survey import ElectricalSurvey, SpectralSurvey
from ..utils.validation import check_series
from ._section import Ground2D, _cells

__all__ = ["SpectralGround2D", "cole_cole"]


def cole_cole(
    frequency: ArrayLike,
    resistivity: ArrayLike,
    chargeability: ArrayLike,
    relaxation_time: ArrayLike,
    frequency_exponent: ArrayLike,
) -> NDArray[np.complex128]:
    """Return the complex resistivity of a Cole-Cole model (ohm.m).

    The arrays can have any shapes that work together.

    Parameters
    ----------
    frequency : array-like
        Frequencies (Hz).
    resistivity : array-like
        Resistivity at very low frequency (ohm.m).
    chargeability : array-like
        From 0 to 1.
    relaxation_time : array-like
        In seconds.
    frequency_exponent : array-like
        From 0 to 1.

    Examples
    --------
    >>> import numpy as np
    >>> from watex.forward import cole_cole
    >>> rho = cole_cole([0.1, 1, 10], 100, 0.1, 0.16, 0.5)
    >>> (1000 * np.angle(rho)).round(1)
    array([-14.8, -21.8, -15.7])
    """
    omega = 2 * np.pi * np.asarray(frequency, dtype=float)
    part = 1j * omega * np.asarray(relaxation_time, dtype=float)
    term = 1 + part ** np.asarray(frequency_exponent, dtype=float)
    lost = np.asarray(chargeability, dtype=float) * (1 - 1 / term)
    return np.asarray(resistivity, dtype=float) * (1 - lost)


@with_docs(SHARED_DOCS)
class SpectralGround2D:
    """A section whose cells follow the Cole-Cole model.

    Use it to see if a SIP survey can find your target.

    Parameters
    ----------
    mesh : Mesh2D
        The cells.
    resistivity : float or array-like
        Resistivity of each cell at very low frequency (ohm.m).
    chargeability : float or array-like
        Chargeability of each cell, from 0 to 1.
    relaxation_time : float or array-like
        Relaxation time of each cell (s).
    frequency_exponent : float or array-like, default=0.5
        Frequency exponent of each cell, from 0 to 1.

    Examples
    --------
    >>> import watex as wx
    >>> plan = wx.make_survey("wenner", n_electrodes=8)
    >>> mesh = wx.Mesh2D.from_survey(plan)
    >>> ground = wx.SpectralGround2D(mesh, 100, 0.1, 1.0)
    >>> bool((ground.at(1).phase < 0).all())
    True
    """

    def __init__(
        self,
        mesh: Mesh2D,
        resistivity: ArrayLike,
        chargeability: ArrayLike,
        relaxation_time: ArrayLike,
        frequency_exponent: ArrayLike = 0.5,
    ) -> None:
        self.mesh = mesh
        self.resistivity = _cells(mesh, resistivity, "resistivity")
        self.chargeability = _cells(
            mesh, chargeability, "chargeability"
        )
        self.relaxation_time = _cells(
            mesh, relaxation_time, "relaxation_time"
        )
        self.frequency_exponent = _cells(
            mesh, frequency_exponent, "frequency_exponent"
        )
        for name in ("resistivity", "relaxation_time"):
            if (getattr(self, name) <= 0).any():
                raise ValidationError(f"`{name}` must be more than 0.")
        part = self.chargeability
        if (part < 0).any() or (part >= 1).any():
            raise ValidationError(
                "`chargeability` is a part of 1 here: 50 mV/V is 0.05."
            )
        c = self.frequency_exponent
        if (c <= 0).any() or (c > 1).any():
            raise ValidationError(
                "`frequency_exponent` must be from 0 to 1."
            )

    def at(self, frequency: float) -> Ground2D:
        """Return the ground at one frequency (Hz)."""
        rho = cole_cole(
            frequency,
            self.resistivity,
            self.chargeability,
            self.relaxation_time,
            self.frequency_exponent,
        )
        return Ground2D(
            self.mesh, np.abs(rho), phase=1000 * np.angle(rho)
        )

    @with_docs(SHARED_DOCS)
    @validate_params(
        {
            "noise": NOT_NEGATIVE,
            "phase_noise": NOT_NEGATIVE,
            "random_state": SEED,
        }
    )
    def simulate(
        self,
        survey: ElectricalSurvey,
        frequency: ArrayLike,
        *,
        noise: float = 0.002,
        phase_noise: float = 0.5,
        random_state: Any = None,
    ) -> SpectralSurvey:
        """Return simulated measurements at several frequencies.

        Parameters
        ----------
        survey : ElectricalSurvey
            Where to measure.
        frequency : array-like
            Frequencies (Hz).
        noise : float, default=0.002
            Usual error of the resistance, as a part of its value.
        phase_noise : float, default=0.5
            Usual error of the phase (mrad).
        %(random_state)s

        Returns
        -------
        SpectralSurvey
        """
        frequency = check_series(frequency, "frequency", positive=True)
        rng = check_random_state(random_state)
        return SpectralSurvey(
            {
                float(f): self.at(f).simulate(
                    survey,
                    noise=noise,
                    phase_noise=phase_noise,
                    random_state=rng,
                )
                for f in frequency
            }
        )
