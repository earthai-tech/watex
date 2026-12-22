from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ...api.docs import SHARED_DOCS
from ...api.registry import register
from ...api.result import Result
from ...api.typing import ArrayLike, NDArray, SurveyLike
from ...base import BaseSurveyModel
from ...decorators import with_docs
from ...exceptions import (
    ConvergenceWarning,
    SurveyError,
    ValidationError,
)
from ...forward import LayeredEarth
from ...inversion import invert
from ...io import read_ves
from ...utils.validation import check_option
from . import _ohmic, _watex1

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_ARRAYS = ("schlumberger", "wenner")
_AREAS = ("basement", "watex1")

# A layer can be ten times more or less resistive, or thick, than the
# starting model, and more if the data ask for it.
_SPREAD = np.log(10)
# Jump of the curve when MN changes that deserves a check: 30 percent.
_JUMP = 0.3
# Depth reached, as a part of AB/2, tried for the starting models.
_REACH = (0.15, 0.4, 1.0)
# Half width of a 95 percent interval, in standard deviations.
_Z95 = 1.96


@register(
    "ves.inversion",
    summary="Resistivity and thickness of the layers under a point",
    status="experimental",
    assumptions=(
        "Horizontal, uniform and isotropic layers. Several models can "
        "explain the same sounding. The intervals come from the "
        "linearized problem around the best one."
    ),
)
@with_docs(SHARED_DOCS)
class VerticalSounding(BaseSurveyModel):
    """Find the layers under a vertical electrical sounding.

    Parameters
    ----------
    n_layers : int, default=3
        Number of layers, with the basement.
    array : {"schlumberger", "wenner"}, default="schlumberger"
        Electrode array. With ``"wenner"``, MN is one third of AB.
    error : float, default=0.05
        Relative error of the measurements. 0.05 means 5 percent.
    initial_model : tuple of two array-like, optional
        Resistivities and thicknesses expected, for example from a
        borehole. The solution stays close to them when the data
        allow it.
    max_iter : int, default=100
        Limit of the solver.
    search_depth : float, default=45
        AB/2 where fractured rock is expected to start (m). The ohmic
        area begins there.
    area_method : {"basement", "watex1"}, default="basement"
        ``"basement"`` compares the curve with a perfectly resistive
        basement. ``"watex1"`` gives the numbers of WATex 0.3.3.
    %(verbose)s

    Attributes
    ----------
    resistivity_ : ndarray
        Resistivity of each layer, from the top (ohm.m).
    thickness_ : ndarray
        Thickness of each layer except the last (m).
    depth_ : ndarray
        Depth of the bottom of each layer except the last (m).
    misfit_ : float
        Usual difference between the data and the model (percent).
    ohmic_area_ : float
        Area between the basement line and the curve (ohm.m2).
    ohmic_ratio_ : float
        The same area divided by the area under the line. 0 is fresh
        rock. It does not depend on the resistivity level.
    layers_ : DataFrame
        One row for each layer, with 95 percent intervals.
    predicted_ : ndarray
        Apparent resistivity of the model at each measurement.
    segments_ : dict
        Factor of the curve measured with each MN/2.
    covariance_ : ndarray
        Covariance of the logarithms of the resistivities, then of the
        thicknesses.
    converged_ : bool
        Whether the solver reached its target.
    n_iter_ : int
        Number of iterations of the solver.
    data_ : DataFrame
        The sounding, as WATex read it.
    fit_log_ : list of str
        What WATex decided, and what the data cannot tell.

    Examples
    --------
    >>> import watex as wx
    >>> sounding = wx.datasets.load_boundiali(sounding="SE4")
    >>> ves = wx.VerticalSounding(n_layers=3).fit(sounding)
    >>> ves.thickness_.round(1)
    array([ 0.8, 29.2])
    """

    _kind = "Vertical electrical sounding"
    _reader = staticmethod(read_ves)
    _results = {
        "resistivity": "ohm.m",
        "thickness": "m",
        "depth": "m",
        "misfit": "%",
        "ohmic_area": "ohm.m2",
        "ohmic_ratio": "",
    }

    def __init__(
        self,
        *,
        n_layers: int = 3,
        array: str = "schlumberger",
        error: float = 0.05,
        initial_model: tuple[ArrayLike, ArrayLike] | None = None,
        max_iter: int = 100,
        search_depth: float = 45.0,
        area_method: str = "basement",
        verbose: int | bool | None = None,
    ) -> None:
        self.n_layers = n_layers
        self.array = array
        self.error = error
        self.initial_model = initial_model
        self.max_iter = max_iter
        self.search_depth = search_depth
        self.area_method = area_method
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        data: SurveyLike,
        *,
        sounding: str | None = None,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> VerticalSounding:
        """Find the layers and measure the ohmic area.

        Parameters
        ----------
        %(data_survey)s
        sounding : str, optional
            Column to read when the file holds several soundings.
        %(columns)s
        %(sheet)s

        Returns
        -------
        VerticalSounding
            The fitted object.
        """
        self._check_options()
        frame = read_ves(
            data, sounding=sounding, columns=columns, sheet=sheet
        )
        log = list(frame.attrs["log"])
        ab2 = frame["ab2"].to_numpy()
        mn2 = frame["mn2"].to_numpy() if "mn2" in frame else None
        observed = np.log(frame["resistivity"].to_numpy())
        needed = 2 * self.n_layers - 1
        if len(np.unique(ab2)) < needed:
            raise SurveyError(
                f"{self.n_layers} layers need at least {needed} "
                f"different AB/2 spacings, got {len(np.unique(ab2))}. "
                "Use fewer layers."
            )

        # MN moves the whole curve where the ground near it is uneven.
        names, segment = np.unique(
            np.zeros(len(ab2)) if mn2 is None else mn2,
            return_inverse=True,
        )
        # In a Wenner array, MN changes at each point by design.
        joined = self.array == "schlumberger" and len(names) > 1
        if not joined:
            names = names[:0]
        jumps = len(names)

        def predict(model: NDArray) -> NDArray:
            layers, factors = np.split(model, [needed])
            curve = np.log(self._response(layers, ab2, mn2))
            return curve + factors[segment] if joined else curve

        jump = _join(np.log(ab2), observed, segment, jumps)
        unshifted = observed - jump[segment] if joined else observed
        prior, starts = self._starts(ab2, np.exp(unshifted))
        solution = invert(
            predict,
            observed,
            error=self.error,
            prior=np.append(prior, jump),
            spread=np.repeat([_SPREAD, self.error], [needed, jumps]),
            starts=[np.append(s, jump) for s in starts],
            max_iter=self.max_iter,
        )
        layers, factors = np.split(solution.model, [needed])
        n = self.n_layers

        self.data_ = frame
        self.resistivity_ = np.exp(layers[:n])
        self.thickness_ = np.exp(layers[n:])
        self.depth_ = np.cumsum(self.thickness_)
        self.covariance_ = solution.covariance[:needed, :needed]
        self.predicted_ = np.exp(observed - solution.residual)
        self.misfit_ = float(
            100 * np.sqrt(np.mean(solution.residual**2))
        )
        self.converged_ = solution.converged
        self.n_iter_ = solution.n_iter
        self.segments_ = {
            float(name): float(np.exp(f))
            for name, f in zip(names, factors, strict=True)
        }
        self.layers_ = self._table()
        shift = factors[segment] if joined else 0.0
        self._curve = (
            pd.Series(observed - shift).groupby(ab2).mean().map(np.exp)
        )
        self._measure_area(frame, log)
        self._explain(log)
        if not solution.converged:
            warnings.warn(
                f"The inversion stopped after {self.max_iter} "
                "iterations. Increase `max_iter`, or use fewer "
                "layers.",
                ConvergenceWarning,
                stacklevel=3,
            )
        return self._finish(log)

    def predict(
        self, ab2: ArrayLike, mn2: ArrayLike | None = None
    ) -> NDArray[np.float64]:
        """Return the apparent resistivity of the layers found.

        Parameters
        ----------
        ab2 : array-like
            Half spacings of the current electrodes (m).
        mn2 : array-like, optional
            Half spacings of the potential electrodes (m).
        """
        self._check_fitted()
        layers = np.log(np.append(self.resistivity_, self.thickness_))
        return self._response(layers, np.asarray(ab2, float), mn2)

    def summary(self) -> Result:
        """Return the results, their units and 95 percent intervals."""
        result = super().summary()
        ranges = {
            f"layer {i}": _interval(row)
            for i, row in self.layers_.iterrows()
        }
        return Result(
            result.kind,
            result,
            units=result.units,
            metadata={**ranges, **result.metadata},
        )

    def plot(
        self, ax: Axes | None = None, *, xscale: str = "linear"
    ) -> Axes:
        """Draw the sounding, the layers and the ohmic area.

        Parameters
        ----------
        ax : matplotlib Axes, optional
            Axes to draw on. New ones are created by default.
        xscale : {"linear", "log"}, default="linear"
            Scale of AB/2. The resistivity is always logarithmic. On
            ``"log"``, the basement line is straight, at 45 degrees.

        Returns
        -------
        matplotlib Axes
        """
        from ._plot import plot_sounding

        self._check_fitted()
        check_option(xscale, ("linear", "log"), "xscale")
        return plot_sounding(self, ax, xscale)

    def _check_options(self) -> None:
        check_option(self.array, _ARRAYS, "array")
        check_option(self.area_method, _AREAS, "area_method")
        for name in ("n_layers", "max_iter"):
            value = getattr(self, name)
            whole = isinstance(value, (int, np.integer))
            if not whole or isinstance(value, bool) or value < 1:
                raise ValidationError(
                    f"`{name}` must be a whole number from 1, got "
                    f"{value!r}."
                )
        for name, hint in (
            ("error", "0.05 for 5 percent"),
            ("search_depth", "45 for 45 m"),
        ):
            value = getattr(self, name)
            number = isinstance(value, (int, float, np.number))
            if not number or not 0 < value < np.inf:
                raise ValidationError(
                    f"`{name}` must be greater than zero, such as "
                    f"{hint}. Got {value!r}."
                )
        if self.error >= 1:
            raise ValidationError(
                f"`error` is a part of 1, so 5 percent is 0.05. Got "
                f"{self.error!r}."
            )

    def _response(
        self, layers: NDArray, ab2: NDArray, mn2: ArrayLike | None
    ) -> NDArray:
        if self.array == "wenner" and mn2 is None:
            mn2 = ab2 / 3
        n = self.n_layers
        ground = LayeredEarth(np.exp(layers[:n]), np.exp(layers[n:]))
        return ground.response(ab2, mn2)

    def _starts(
        self, ab2: NDArray, observed: NDArray
    ) -> tuple[NDArray, list[NDArray]]:
        """Return the expected model and the models to start from."""
        n = self.n_layers
        if self.initial_model is not None:
            try:
                resistivity, thickness = self.initial_model
            except (TypeError, ValueError):
                raise ValidationError(
                    "`initial_model` must hold two lists, such as "
                    "([100, 20, 500], [2, 15])."
                ) from None
            ground = LayeredEarth(resistivity, thickness)
            if len(ground.resistivity) != n:
                raise ValidationError(
                    f"`initial_model` has {len(ground.resistivity)} "
                    f"layers but `n_layers` is {n}."
                )
            given = np.log(
                np.append(ground.resistivity, ground.thickness)
            )
            return given, [given]

        order = np.argsort(ab2, kind="stable")
        log_x, log_y = np.log(ab2[order]), np.log(observed[order])
        # Spacings that share the curve in n equal parts.
        edges = np.linspace(log_x[0], log_x[-1], n + 1)
        middle = np.interp((edges[1:] + edges[:-1]) / 2, log_x, log_y)
        bottom = np.exp(edges[1:-1])
        thickness = np.diff(bottom, prepend=0)
        # The curve is smoother than the ground, so also try layers
        # with more contrast.
        ends = np.interp(edges, log_x, log_y)
        slope = 2 * np.diff(ends)
        contrast = np.zeros(n)
        contrast[-1:] = slope[-1:]
        contrast[1:-1] = (slope[1:-1] - slope[2:]) / 2
        starts = [
            np.append(
                middle + sharp * contrast, np.log(reach * thickness)
            )
            for sharp in (0, 1, 2)
            for reach in _REACH
        ]
        prior = np.append(np.full(n, log_y.mean()), starts[1][n:])
        return prior, starts

    def _table(self) -> pd.DataFrame:
        values = np.append(self.resistivity_, self.thickness_)
        spread = np.exp(_Z95 * np.sqrt(np.diag(self.covariance_)))
        n = self.n_layers
        columns = {}
        for name, part in (
            ("resistivity", slice(None, n)),
            ("thickness", slice(n, None)),
        ):
            for end, value in (
                ("", values),
                ("_low", values / spread),
                ("_high", values * spread),
            ):
                column = value[part]
                columns[name + end] = np.append(
                    column, [np.nan] * (n - len(column))
                )
        return pd.DataFrame(
            columns, index=pd.RangeIndex(1, n + 1, name="layer")
        )

    def _measure_area(
        self, frame: pd.DataFrame, log: list[str]
    ) -> None:
        ab2 = self._curve.index.to_numpy()
        start = float(self.search_depth)
        self.ohmic_area_ = self.ohmic_ratio_ = float("nan")
        if not ab2[0] <= start < ab2[-1]:
            log.append(
                f"No ohmic area: `search_depth` is {start:g} m but "
                f"AB/2 goes from {ab2[0]:g} to {ab2[-1]:g} m."
            )
            return
        area, self.ohmic_ratio_ = _ohmic.ohmic_area(
            ab2, self._curve.to_numpy(), start
        )
        if self.area_method == "watex1":
            area = _watex1.ohmic_area(
                frame["ab2"].to_numpy(),
                frame["resistivity"].to_numpy(),
                start,
            )
        self.ohmic_area_ = area

    def _explain(self, log: list[str]) -> None:
        """Say what the data cannot tell."""
        if self.misfit_ > 200 * self.error:
            log.append(
                f"The model misses the data by {self.misfit_:.0f} "
                f"percent, more than the {100 * self.error:g} percent "
                f"expected. Try n_layers={self.n_layers + 1}."
            )
        for factor in self.segments_.values():
            if abs(np.log(factor)) > _JUMP:
                log.append(
                    "The curve jumps where MN changes. Check these "
                    "measurements."
                )
                break
        n, cov = self.n_layers, self.covariance_
        for i in range(n - 1):
            j = n + i
            if np.sqrt(cov[j, j]) * _Z95 < np.log(2):
                continue
            both = cov[i, i] + cov[j, j]
            product = np.sqrt(max(both + 2 * cov[i, j], 0)) * _Z95
            ratio = np.sqrt(max(both - 2 * cov[i, j], 0)) * _Z95
            text = (
                f"The thickness of layer {i + 1} is uncertain by more "
                "than a factor 2."
            )
            rho, thick = self.resistivity_[i], self.thickness_[i]
            if min(product, ratio) < np.log(1.5):
                known = (
                    "resistivity x thickness = "
                    f"{rho * thick:.3g} ohm.m2"
                    if product < ratio
                    else "thickness / resistivity = "
                    f"{thick / rho:.3g} S"
                )
                text += f" The data only fix {known}."
            log.append(text)


def _join(
    position: NDArray, curve: NDArray, segment: NDArray, count: int
) -> NDArray:
    """Return the shift of each segment, from the spacings they share.

    The shifts have a mean of zero over the sounding, because nothing
    tells which segment is right.
    """
    if count == 0:
        return np.empty(0)
    rows, gaps = [np.bincount(segment, minlength=count)], [0.0]
    for i, j in zip(*np.triu_indices(len(curve), 1), strict=True):
        if position[i] == position[j] and segment[i] != segment[j]:
            row = np.zeros(count)
            row[segment[i]], row[segment[j]] = 1, -1
            rows.append(row)
            gaps.append(curve[i] - curve[j])
    return np.linalg.lstsq(np.array(rows), np.array(gaps), rcond=None)[
        0
    ]


def _interval(row: pd.Series) -> str:
    def show(name: str, unit: str) -> str:
        low, high = row[f"{name}_low"], row[f"{name}_high"]
        low, high = (float(f"{v:.3g}") for v in (low, high))
        return f"{low:g} to {high:g} {unit}"

    text = f"95% interval {show('resistivity', 'ohm.m')}"
    if np.isfinite(row["thickness"]):
        text += f", {show('thickness', 'm')} thick"
    return text
