from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.registry import register
from ..api.typing import ArrayLike, NDArray
from ..compat.sklearn import POSITIVE
from ..decorators import with_docs
from ..exceptions import SurveyError
from ..utils.validation import check_series
from ._curve import CurveModel, Parameter

if TYPE_CHECKING:
    from matplotlib.axes import Axes

# Smallest error of a value, as a part of the largest value.
_FLOOR = 0.01


@register(
    "tdip.stretched_exponential",
    summary="Decay curve of time-domain induced polarization",
    assumptions="One smooth decay after the current stops.",
)
@with_docs(SHARED_DOCS)
class StretchedExponential(CurveModel):
    """Fit a decay curve of time-domain induced polarization.

    The curve is ``m * exp(-(time / t)**b)``.

    Parameters
    ----------
    error : float, default=0.03
        Relative error of the values. It is never less than 1% of the
        largest value.
    %(verbose)s

    Attributes
    ----------
    chargeability_ : float
        ``m``, at time zero, in the unit of the data.
    relaxation_time_ : float
        ``t``, in the unit of the time.
    stretching_ : float
        ``b``, from 0 to 1. With 1, it is a simple exponential.
    misfit_ : float
        Usual difference between the data and the model, in units of
        the error.
    intervals_ : DataFrame
        ``value`` of each parameter, with the ``low`` and ``high``
        ends of its 95% interval.
    data_ : DataFrame
        The curve: time and chargeability.
    fit_log_ : list of str
        What WATex decided, and what to check.

    Examples
    --------
    >>> import numpy as np
    >>> from watex.petrophysics import StretchedExponential
    >>> time = np.linspace(0.05, 2, 20)
    >>> curve = 30 * np.exp(-((time / 0.5) ** 0.6))
    >>> model = StretchedExponential().fit(time, curve)
    >>> round(model.relaxation_time_, 1)
    0.5
    """

    _kind = "Stretched exponential decay"
    _results = {
        "chargeability": "",
        "relaxation_time": "",
        "stretching": "",
        "misfit": "",
    }

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "error": POSITIVE,
    }

    def __init__(
        self, *, error: float = 0.03, verbose: int | bool | None = None
    ) -> None:
        self.error = error
        self.verbose = verbose

    def fit(
        self, time: ArrayLike, chargeability: ArrayLike
    ) -> StretchedExponential:
        """Find the parameters of a decay curve.

        Parameters
        ----------
        time : array-like
            Time since the current stopped, such as the middle of each
            window.
        chargeability : array-like
            Value of each window, for example in mV/V.

        Returns
        -------
        StretchedExponential
            The fitted object.
        """
        time = check_series(time, "time", positive=True)
        curve = check_series(chargeability, "chargeability")
        if len(time) != len(curve):
            raise SurveyError(
                "Time and chargeability must have the same number of "
                "values."
            )
        if len(np.unique(time)) < 4:
            raise SurveyError("A decay curve needs at least 4 times.")
        top = float(curve.max())
        if np.median(curve) <= 0:
            raise SurveyError(
                "Most values are zero or negative. This is not a "
                "normal decay. Check the electrodes, or leave out "
                "this curve."
            )
        log: list[str] = []
        self.data_ = pd.DataFrame(
            {"time": time, "chargeability": curve}
        ).sort_values("time", ignore_index=True)
        time, curve = self.data_.to_numpy().T
        middle = float(np.exp(np.log(time).mean()))
        values = self._solve(
            lambda v: v[0] * np.exp(-((time / v[1]) ** v[2])),
            curve,
            np.maximum(self.error * np.abs(curve), _FLOOR * top),
            [
                Parameter("chargeability", top, 2.0),
                Parameter("relaxation_time", middle, 3.0),
                Parameter("stretching", 0.5, 1.5, True),
            ],
            [
                [top, middle * k, b]
                for k in (0.2, 1, 5)
                for b in (0.4, 0.8)
            ],
            log,
        )
        self._values = values
        (
            self.chargeability_,
            self.relaxation_time_,
            self.stretching_,
        ) = map(float, values)
        if not time[0] <= self.relaxation_time_ <= time[-1]:
            log.append(
                f"The relaxation time {self.relaxation_time_:.2g} is "
                "outside the measured times. Do not trust it."
            )
        return self._finish(log)

    def predict(self, time: ArrayLike) -> NDArray[np.float64]:
        """Return the value of the curve at other times."""
        self._check_fitted()
        time = np.asarray(time, dtype=float)
        m, t, b = self._values
        return m * np.exp(-((time / t) ** b))

    @with_docs(SHARED_DOCS)
    def plot(self, ax: Axes | None = None) -> Axes:
        """Draw the curve and the model.

        Parameters
        ----------
        %(ax)s

        Returns
        -------
        matplotlib Axes
        """
        from ._plot import plot_decay

        self._check_fitted()
        return plot_decay(self, ax)
