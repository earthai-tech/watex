from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.stats import t as student

from ..api.docs import SHARED_DOCS
from ..api.registry import Reference, register
from ..api.result import Result
from ..api.typing import ArrayLike, NDArray, SurveyLike
from ..base import BaseSurveyModel
from ..decorators import with_docs
from ..exceptions import (
    ConvergenceWarning,
    SurveyError,
    ValidationError,
    WatexWarning,
)
from ..inversion import invert
from ..io import read_pumping
from ..utils.units import FLOW_UNITS, TIME_UNITS, to_si
from ..utils.validation import check_option, check_series
from . import _theis
from ._line import fit_line

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_METHODS = ("theis", "cooper_jacob", "recovery")
_YEAR = 365.25 * 86400
# Usual accuracy of a water level probe (m).
_ACCURACY = 0.01
_MIN_POINTS = 4


@register(
    "pumping.theis",
    summary="Transmissivity and storativity from a pumping test",
    status="experimental",
    assumptions=(
        "Confined, uniform aquifer without limits. Constant flow, and "
        "a well that crosses the whole aquifer."
    ),
    reference=Reference(
        authors=("Theis, C. V.",),
        year=1935,
        title=(
            "The relation between the lowering of the piezometric "
            "surface and the rate and duration of discharge of a "
            "well using ground-water storage"
        ),
        journal="Transactions, American Geophysical Union",
        volume="16",
        pages="519-524",
        doi="10.1029/TR016i002p00519",
    ),
)
@with_docs(SHARED_DOCS)
class PumpingTest(BaseSurveyModel):
    """Measure how an aquifer carries and stores water.

    Parameters
    ----------
    method : {"theis", "cooper_jacob", "recovery"}, default="theis"
        ``"theis"`` fits the whole curve. ``"cooper_jacob"`` fits a
        straight line to the late points. ``"recovery"`` uses the
        water level after the pump stops (Theis recovery).
    time_unit : {"s", "min", "h", "day"}, default="min"
        Unit of all the times you give.
    %(flow_unit)s
    %(verbose)s

    Attributes
    ----------
    transmissivity_ : float
        How easily water crosses the aquifer (m2/s).
    storativity_ : float
        Part of water released by the aquifer. ``nan`` when the test
        cannot give it.
    misfit_ : float
        Usual difference between the data and the model (m).
    intervals_ : dict
        95 percent interval of each parameter.
    used_ : ndarray of bool
        Measurements used by the method.
    data_ : DataFrame
        The test, as WATex read it.
    fit_log_ : list of str
        What WATex decided, and what the test shows.

    Examples
    --------
    >>> import pandas as pd
    >>> import watex as wx
    >>> field = pd.DataFrame(
    ...     {
    ...         "time": [1, 3, 10, 30, 100, 300],
    ...         "drawdown": [0.17, 0.42, 0.75, 1.07, 1.43, 1.77],
    ...     }
    ... )
    >>> test = wx.PumpingTest()
    >>> test = test.fit(field, pumping_rate=6, radius=20)
    >>> print(f"{test.transmissivity_:.1e}")
    4.4e-04
    """

    _kind = "Pumping test"
    _reader = staticmethod(read_pumping)
    _results = {
        "transmissivity": "m2/s",
        "storativity": "",
        "misfit": "m",
    }

    def __init__(
        self,
        *,
        method: str = "theis",
        time_unit: str = "min",
        flow_unit: str = "m3/h",
        verbose: int | bool | None = None,
    ) -> None:
        self.method = method
        self.time_unit = time_unit
        self.flow_unit = flow_unit
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        data: SurveyLike,
        *,
        pumping_rate: float,
        radius: float | None = None,
        pumping_time: float | None = None,
        static_level: float | None = None,
        start: float = 0.0,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> PumpingTest:
        """Find the properties of the aquifer.

        Parameters
        ----------
        %(data_survey)s
            It needs the time and the drawdown, or the time and the
            depth of the water. For a recovery, the time starts when
            the pump stops.
        pumping_rate : float
            Constant flow of the pump, in ``flow_unit``.
        radius : float, optional
            Distance from the pumped borehole to the one where the
            water is measured (m). Leave it out when they are the
            same borehole.
        pumping_time : float, optional
            How long the pump worked before the recovery.
        static_level : float, optional
            Depth of the water before pumping (m), when the file gives
            the depth of the water.
        start : float, default=0
            Ignore the measurements before this time. The first ones
            can come from the water stored in the borehole.
        %(columns)s
        %(sheet)s

        Returns
        -------
        PumpingTest
            The fitted object.
        """
        check_option(self.method, _METHODS, "method")
        check_option(self.time_unit, TIME_UNITS, "time_unit")
        check_option(self.flow_unit, FLOW_UNITS, "flow_unit")
        recovery = self.method == "recovery"
        _positive(pumping_rate, "pumping_rate")
        if radius is not None:
            _positive(radius, "radius")
        if recovery and pumping_time is None:
            raise ValidationError(
                "A recovery needs `pumping_time`, how long the pump "
                f"worked, in {self.time_unit!r}."
            )
        if pumping_time is not None:
            _positive(pumping_time, "pumping_time")
            if not recovery:
                raise ValidationError(
                    "`pumping_time` is only for method='recovery'."
                )
        frame = read_pumping(
            data,
            static_level=static_level,
            columns=columns,
            sheet=sheet,
        )
        log = list(frame.attrs["log"])
        used = (frame["time"] >= start).to_numpy()
        if used.sum() < _MIN_POINTS:
            raise SurveyError(
                f"The test needs at least {_MIN_POINTS} measurements "
                f"after `start`, got {used.sum()}."
            )
        self._rate = float(to_si(pumping_rate, self.flow_unit))
        self._radius = radius
        self._pumped = (
            None
            if pumping_time is None
            else float(to_si(pumping_time, self.time_unit))
        )
        time = to_si(frame["time"].to_numpy(), self.time_unit)
        depth = frame["drawdown"].to_numpy()
        if np.ptp(depth[used]) == 0:
            raise SurveyError(
                "The drawdown does not change, so the test says "
                "nothing about the aquifer."
            )
        solve = getattr(self, f"_fit_{self.method}")
        model, covariance, used = solve(time, depth, used, log)

        self.data_ = frame
        self.used_ = used
        self._model = model
        self.transmissivity_ = float(np.exp(model[0]))
        # Student, because a short test leaves few points.
        width = student.ppf(0.975, used.sum() - 2)
        spread = width * np.sqrt(np.diag(covariance))
        low, high = np.exp(model - spread), np.exp(model + spread)
        self.intervals_ = {
            "transmissivity": (float(low[0]), float(high[0]))
        }
        self.storativity_ = float("nan")
        if recovery:
            pass
        elif radius is None:
            log.append(
                "The water was measured in the pumped borehole, "
                "which cannot give the storativity."
            )
        else:
            self.storativity_ = float(np.exp(model[1])) / radius**2
            self.intervals_["storativity"] = (
                float(low[1]) / radius**2,
                float(high[1]) / radius**2,
            )
            if self.storativity_ > 0.5:
                log.append(
                    f"A storativity of {self.storativity_:.2g} is "
                    "not possible. Check the units, the flow and the "
                    "radius."
                )
        residual = depth[used] - self._drawdown(time[used])
        self.misfit_ = float(np.sqrt(np.mean(residual**2)))
        self._late = (
            None
            if recovery
            else self._look_late(time[used], depth[used], log)
        )
        return self._finish(log)

    def predict(self, time: ArrayLike) -> NDArray[np.float64]:
        """Return the drawdown of the model (m).

        Parameters
        ----------
        time : array-like
            Time since the pump started, or since it stopped for a
            recovery, in ``time_unit``.
        """
        self._check_fitted()
        time = check_series(time, "time", positive=True)
        return self._drawdown(to_si(time, self.time_unit))

    def long_term_yield(
        self, available_drawdown: float, *, years: float
    ) -> float:
        """Return the flow that the borehole can give for years.

        The drawdown reaches ``available_drawdown`` at the end, with
        the pump always on and no recharge. If the end of the test
        shows a limit of the aquifer, WATex continues that trend.

        Parameters
        ----------
        available_drawdown : float
            Drawdown you accept in the borehole (m), for example from
            the static level to a safe height above the pump.
        years : float
            Duration of the pumping.

        Returns
        -------
        float
            In ``flow_unit``. It is an estimate: a test of a few hours
            says little about years. Check it with a long test.

        Warns
        -----
        WatexWarning
            If the result is more than the flow of the test.
        """
        self._check_fitted()
        _positive(available_drawdown, "available_drawdown")
        _positive(years, "years")
        if self.method == "recovery" or self._radius is not None:
            raise ValidationError(
                "The long-term yield needs the drawdown of the pumped "
                "borehole while the pump works. Fit that test, "
                "without `radius`, and with 'theis' or "
                "'cooper_jacob'."
            )
        seconds = years * _YEAR
        final = float(self._drawdown(np.array([seconds]))[0])
        if self._late is not None:
            last, level, rise = self._late
            final = max(final, level + rise * np.log(seconds / last))
        flow = self._rate * available_drawdown / final
        if flow > 1.01 * self._rate:
            warnings.warn(
                "The long-term yield is more than the flow of the "
                "test. The borehole loses more energy at a higher "
                "flow, so test it at that flow first.",
                WatexWarning,
                stacklevel=2,
            )
        return float(flow / to_si(1, self.flow_unit))

    def summary(self) -> Result:
        """Return the results, their units and 95 percent intervals."""
        result = super().summary()
        ranges = {
            f"{name} 95% interval": f"{low:.2g} to {high:.2g}"
            for name, (low, high) in self.intervals_.items()
        }
        return Result(
            result.kind,
            result,
            units=result.units,
            metadata={
                "method": self.method,
                **ranges,
                **result.metadata,
                "assumes": "confined, uniform aquifer without limits",
            },
        )

    def plot(self, ax: Axes | None = None) -> Axes:
        """Draw the measurements and the model.

        Parameters
        ----------
        ax : matplotlib Axes, optional
            Axes to draw on. New ones are created by default.

        Returns
        -------
        matplotlib Axes
        """
        from ._plot import plot_test

        self._check_fitted()
        return plot_test(self, ax)

    def _drawdown(self, time: NDArray) -> NDArray:
        """Drawdown of the model, times in seconds."""
        if self.method == "recovery":
            rise, level = self._recovery
            return level + rise * np.log1p(self._pumped / time)
        transmissivity, storage = np.exp(self._model)
        return _theis.drawdown(
            time, self._rate, transmissivity, storage
        )

    def _fit_cooper_jacob(
        self, time: NDArray, depth: NDArray, used: NDArray, log: list
    ) -> tuple[NDArray, NDArray, NDArray]:
        kept = used
        for _ in range(20):
            line = fit_line(np.log(time[kept]), depth[kept])
            _check_rise(line.slope)
            model = np.array(
                _theis.from_line(line.level, line.slope, self._rate)
            )
            u = np.exp(model[1] - model[0]) / (4 * time)
            late = used & (u <= _theis.SMALL_U)
            if late.sum() < _MIN_POINTS:
                raise SurveyError(
                    "The test is too short for the line of Cooper and "
                    f"Jacob: only {late.sum()} measurement(s) are "
                    "late enough. Use method='theis'."
                )
            if (late == kept).all():
                break
            kept = late
        if kept.sum() < used.sum():
            log.append(
                f"{used.sum() - kept.sum()} early measurement(s) were "
                "left out, where the straight line is not valid."
            )
        # Derivatives of log(T) and log(r2 S) by level and slope.
        level, rise = line.level, line.slope
        change = np.array(
            [
                [0, -1 / rise],
                [-1 / rise, -1 / rise + level / rise**2],
            ]
        )
        return model, change @ line.covariance @ change.T, kept

    def _fit_theis(
        self, time: NDArray, depth: NDArray, used: NDArray, log: list
    ) -> tuple[NDArray, NDArray, NDArray]:
        x, y = time[used], depth[used]
        half = np.log(x) >= np.median(np.log(x))
        line = fit_line(np.log(x[half]), y[half])
        # A flat end has no slope, so take the mean one.
        rise = max(line.slope, np.ptp(y) / np.ptp(np.log(x)) / 3)
        level = y[half].mean() - rise * np.log(x[half]).mean()
        first = np.array(_theis.from_line(level, rise, self._rate))
        solution = invert(
            lambda m: _theis.drawdown(x, self._rate, *np.exp(m)),
            y,
            error=_ACCURACY,
            prior=first,
            # Wide enough to have no effect on a normal test. Losses
            # in a pumped borehole change its apparent storage a lot.
            spread=np.array([10.0, 100.0]),
            starts=[first, first + [0.7, 2.0], first - [0.7, 2.0]],
        )
        if not solution.converged:
            warnings.warn(
                "The Theis curve could not be fitted well. Check the "
                "flow, the units and the first measurements.",
                ConvergenceWarning,
                stacklevel=4,
            )
        return solution.model, solution.covariance, used

    def _fit_recovery(
        self, time: NDArray, depth: NDArray, used: NDArray, log: list
    ) -> tuple[NDArray, NDArray, NDArray]:
        ratio = np.log1p(self._pumped / time[used])
        line = fit_line(ratio, depth[used])
        _check_rise(line.slope)
        self._recovery = line.slope, line.level
        # The line should reach zero when the recovery is complete.
        if abs(line.level) > max(0.1 * depth[used].max(), _ACCURACY):
            log.append(
                f"The recovery ends at {line.level:.2f} m, not at "
                "zero. Recharge, a limit of the aquifer or a wrong "
                "static level can explain it."
            )
        model = np.log([self._rate / (4 * np.pi * line.slope)])
        variance = line.covariance[1, 1] / line.slope**2
        return model, np.array([[variance]]), used

    def _look_late(
        self, time: NDArray, depth: NDArray, log: list[str]
    ) -> tuple[float, float, float] | None:
        """Compare the last trend with the model.

        Return the end of the test and its trend when the drawdown
        grows faster than the model.
        """
        x = np.log(time)
        late = x >= x[-1] - np.log(3)
        if late.sum() < 4:
            late = np.arange(len(x)) >= len(x) - 4
        line = fit_line(x[late], depth[late])
        expected = fit_line(x[late], self._drawdown(time[late])).slope
        doubt = 3 * np.sqrt(line.covariance[1, 1])
        doubt += 2 * _ACCURACY / np.ptp(x[late])
        if line.slope > 1.1 * expected + doubt:
            log.append(
                "At the end, the drawdown grows faster than the "
                "model. "
                "The aquifer may have a limit nearby, and the "
                "transmissivity may be wrong."
            )
            level = line.level + line.slope * x[-1]
            return float(time[-1]), level, line.slope
        if line.slope < 0.9 * expected - doubt:
            log.append(
                "At the end, the drawdown grows more slowly than the "
                "model. The aquifer may receive water, and the "
                "transmissivity may be wrong."
            )
        return None


def _positive(value: Any, name: str) -> None:
    number = isinstance(value, (int, float, np.number))
    if not number or not 0 < value < np.inf:
        raise ValidationError(
            f"`{name}` must be greater than zero, got {value!r}."
        )


def _check_rise(slope: float) -> None:
    if slope <= 0:
        raise SurveyError(
            "The water moves the wrong way for this method. Check "
            "that the file holds a pumping, or a recovery with "
            "method='recovery'."
        )
