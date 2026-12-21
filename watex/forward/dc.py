"""Direct-current response of horizontal layers."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from ..api.registry import Reference, register
from ..api.typing import ArrayLike, NDArray
from ..backends import get_backend
from ..exceptions import ValidationError
from ..utils.validation import check_series

__all__ = ["LayeredEarth"]

# Electrode MN of finite length: points of the Gauss-Legendre rule.
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(5)


@lru_cache(maxsize=1)
def _filter() -> tuple[NDArray, NDArray]:
    """Return abscissas and weights of the digital linear filter.

    The weights solve, by least squares, the known integral pair
    ``exp(-a x)`` and ``s**3 / (a**2 + s**2)**1.5``.
    """
    x = np.exp(np.arange(-9, 9.01, 0.12))
    a = np.exp(np.linspace(-9, 9, 600))
    # The last row makes a uniform earth return its own resistivity.
    kernel = np.vstack(
        [np.exp(-np.outer(a, x)), np.full(x.size, 30.0)]
    )
    known = np.append((a**2 + 1) ** -1.5, 30.0)
    weights = np.linalg.lstsq(kernel, known, rcond=1e-11)[0]
    return x, weights


@register(
    "ves.forward",
    summary="Apparent resistivity over horizontal layers",
    status="experimental",
    assumptions="Horizontal, uniform and isotropic layers.",
    reference=Reference(
        authors=("Koefoed, O.",),
        year=1970,
        title=(
            "A fast method for determining the layer distribution "
            "from the raised kernel function in geoelectrical "
            "sounding"
        ),
        journal="Geophysical Prospecting",
        volume="18",
        pages="564-570",
        doi="10.1111/j.1365-2478.1970.tb02129.x",
    ),
)
class LayeredEarth:
    """A ground made of horizontal layers.

    Parameters
    ----------
    resistivity : array-like
        Resistivity of each layer, from the top (ohm.m). The last one
        goes down without end.
    thickness : array-like
        Thickness of each layer except the last (m).

    Examples
    --------
    >>> from watex.forward import LayeredEarth
    >>> ground = LayeredEarth([100, 20, 500], [2, 15])
    >>> ground.response([1, 10, 100]).round(1)
    array([ 98.2,  25.5, 105.7])
    """

    def __init__(
        self, resistivity: ArrayLike, thickness: ArrayLike = ()
    ) -> None:
        self.resistivity = check_series(
            resistivity, "resistivity", positive=True
        )
        self.thickness = check_series(
            thickness, "thickness", min_size=0, positive=True
        )
        if len(self.thickness) != len(self.resistivity) - 1:
            raise ValidationError(
                f"{len(self.resistivity)} layers need "
                f"{len(self.resistivity) - 1} thickness value(s), "
                f"because the last layer has none. Got "
                f"{len(self.thickness)}."
            )

    def response(
        self, ab2: ArrayLike, mn2: ArrayLike | None = None
    ) -> NDArray[np.float64]:
        """Return the apparent resistivity that would be measured.

        Parameters
        ----------
        ab2 : array-like
            Half the distance between the current electrodes (m).
        mn2 : array-like, optional
            Half the distance between the potential electrodes (m). By
            default, MN is very small, as Schlumberger assumed. Use
            ``ab2 / 3`` for a Wenner array.
        """
        ab2 = check_series(ab2, "ab2", positive=True)
        if mn2 is None:
            return self._gradient(ab2)
        mn2 = check_series(
            np.broadcast_to(mn2, ab2.shape), "mn2", positive=True
        )
        if (mn2 >= ab2).any():
            raise ValidationError("`mn2` must be smaller than `ab2`.")
        # The potential between M and N is the mean of the gradient
        # response over 1/r, from A to M and from A to N.
        near, far = 1 / (ab2 - mn2), 1 / (ab2 + mn2)
        middle, half = (near + far) / 2, (near - far) / 2
        distance = 1 / (middle + half * _NODES[:, None])
        values = self._gradient(distance.ravel())
        return _WEIGHTS @ values.reshape(distance.shape) / 2

    def _gradient(self, distance: NDArray) -> NDArray:
        xp = get_backend().xp
        x, weights = _filter()
        wave = xp.asarray(x) / xp.asarray(distance)[:, None]
        # Koefoed's recurrence, from the bottom to the top.
        total = xp.full(wave.shape, self.resistivity[-1])
        for rho, thick in zip(
            self.resistivity[-2::-1], self.thickness[::-1], strict=True
        ):
            t = xp.tanh(wave * thick)
            total = (total + rho * t) / (1 + total * t / rho)
        # The filter can go below zero over an extreme contrast.
        lowest = self.resistivity.min() * 1e-6
        return xp.maximum(total @ xp.asarray(weights), lowest)
