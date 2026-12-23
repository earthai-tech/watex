from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from ..api.docs import SHARED_DOCS
from ..api.registry import Reference, register
from ..api.typing import ArrayLike, NDArray
from ..base import BaseSurveyModel
from ..compat.sklearn import POSITIVE
from ..decorators import with_docs
from ..exceptions import SurveyError, ValidationError
from ..utils.validation import check_series
from ._curve import CurveModel, Parameter

if TYPE_CHECKING:
    from matplotlib.axes import Axes

# A computed fraction can pass 1 by this much and still count as 1.
_NOISE = 0.05

_ARCHIE = Reference(
    authors=("Archie, G. E.",),
    year=1942,
    title=(
        "The Electrical Resistivity Log as an Aid in Determining Some "
        "Reservoir Characteristics"
    ),
    journal="Transactions of the AIME",
    volume="146",
    doi="10.2118/942054-G",
)
_WAXMAN = Reference(
    authors=("Waxman, M. H.", "Smits, L. J. M."),
    year=1968,
    title="Electrical Conductivities in Oil-Bearing Shaly Sands",
    journal="Society of Petroleum Engineers Journal",
    volume="8",
    pages="107-122",
    doi="10.2118/1863-A",
)

_DOCS = SHARED_DOCS | {
    "porosity": """
        porosity : array-like
            Connected porosity, as a fraction from 0 to 1.
        """,
    "resistivity": """
        resistivity : array-like
            Resistivity of the rock (ohm.m).
        """,
    "water": """
        water_resistivity : float or array-like
            Resistivity of the water in the pores (ohm.m).
        """,
    "saturation": """
        saturation : float or array-like, default=1.0
            Part of the pores filled with water, from 0 to 1.
        """,
    "error": """
        error : float, default=0.05
            Relative error of the resistivity.
        """,
    "attributes": """
        misfit_ : float
            Usual difference between the data and the model, in units
            of the error.
        data_ : DataFrame
            The samples.
        fit_log_ : list of str
            What WATex decided, and what to check.
        """,
    "intervals": """
        intervals_ : DataFrame
            ``value`` of each fitted parameter, with the ``low`` and
            ``high`` ends of its 95% interval.
        """,
}


@with_docs(_DOCS)
def archie(
    porosity: ArrayLike,
    water_resistivity: ArrayLike,
    *,
    saturation: ArrayLike = 1.0,
    tortuosity: float = 1.0,
    cementation: float = 2.0,
    saturation_exponent: float = 2.0,
) -> Any:
    """Return the resistivity of a clean rock by Archie's law.

    Use it when no sample is available to fit :class:`ArchieModel`.

    Parameters
    ----------
    %(porosity)s
    %(water)s
    %(saturation)s
    tortuosity, cementation, saturation_exponent : float
        ``a``, ``m`` and ``n`` of the law. They change with the rock.

    Returns
    -------
    float or ndarray
        Resistivity (ohm.m).

    Examples
    --------
    >>> from watex.petrophysics import archie
    >>> float(archie(0.2, 10.0).round(1))
    250.0
    """
    return (
        tortuosity
        * _positive(water_resistivity, "water_resistivity")
        * _fraction(porosity, "porosity") ** -cementation
        * _fraction(saturation, "saturation") ** -saturation_exponent
    )


class _RockModel(BaseSurveyModel):
    """What the models fitted on rock samples share."""

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "error": POSITIVE
    }

    def _frame(self, least: int, **columns: ArrayLike) -> None:
        """Check the samples and keep them in ``data_``."""
        sizes = {np.size(v) for v in columns.values()} - {1}
        if len(sizes) > 1:
            raise SurveyError(
                "The samples must have the same number of values in "
                f"{', '.join(columns)}."
            )
        size = sizes.pop() if sizes else 1
        if size < least:
            raise SurveyError(
                f"{type(self).__name__} needs at least {least} "
                f"samples, got {size}."
            )
        out = {}
        for name, values in columns.items():
            values = np.broadcast_to(np.asarray(values), (size,))
            check = check_series(values, name)
            if name in ("porosity", "saturation"):
                _fraction(check, name)
            elif name == "cation_exchange":
                if (check < 0).any():
                    raise ValidationError(
                        "`cation_exchange` must be zero or more."
                    )
            else:
                _positive(check, name)
            out[name] = check
        self.data_ = pd.DataFrame(out)

    @with_docs(_DOCS)
    def plot(self, ax: Axes | None = None) -> Axes:
        """Compare the resistivity of the model with the samples.

        Parameters
        ----------
        %(ax)s

        Returns
        -------
        matplotlib Axes
        """
        from ._plot import plot_samples

        self._check_fitted()
        inputs = self.data_.drop(columns="resistivity")
        return plot_samples(self, self.predict(**inputs), ax)


@register(
    "rock.archie",
    summary="Resistivity of a clean rock from its porosity",
    assumptions=(
        "No clay and no surface conduction. The water carries all "
        "the current."
    ),
    reference=_ARCHIE,
)
@with_docs(_DOCS)
class ArchieModel(CurveModel, _RockModel):
    """Fit Archie's law on rock samples.

    ``resistivity = a * water * porosity**-m * saturation**-n``. Then
    use it to find the porosity or the saturation from a resistivity.

    Parameters
    ----------
    tortuosity : float or None, default=1.0
        ``a``. With None, it is fitted, which needs samples with very
        different porosities.
    saturation_exponent : float, optional
        ``n``. By default, it is fitted when the saturation changes
        between the samples, and is 2 otherwise.
    %(error)s
    %(verbose)s

    Attributes
    ----------
    tortuosity_ : float
        ``a``.
    cementation_ : float
        ``m``.
    saturation_exponent_ : float
        ``n``.
    %(intervals)s
    %(attributes)s

    See Also
    --------
    WaxmanSmitsModel : For rocks with clay.

    Examples
    --------
    >>> from watex.petrophysics import ArchieModel, archie
    >>> porosity = [0.1, 0.15, 0.2, 0.3]
    >>> samples = archie(porosity, 10, cementation=1.8)
    >>> model = ArchieModel().fit(porosity, samples, 10)
    >>> round(model.cementation_, 2)
    1.8
    >>> float(model.porosity(200, 10).round(2))
    0.19
    """

    _kind = "Archie's law"
    _results = {
        "tortuosity": "",
        "cementation": "",
        "saturation_exponent": "",
        "misfit": "",
    }

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        **_RockModel._parameter_constraints,
        "tortuosity": [*POSITIVE, None],
        "saturation_exponent": [*POSITIVE, None],
    }

    def __init__(
        self,
        *,
        tortuosity: float | None = 1.0,
        saturation_exponent: float | None = None,
        error: float = 0.05,
        verbose: int | bool | None = None,
    ) -> None:
        self.tortuosity = tortuosity
        self.saturation_exponent = saturation_exponent
        self.error = error
        self.verbose = verbose

    @with_docs(_DOCS)
    def fit(
        self,
        porosity: ArrayLike,
        resistivity: ArrayLike,
        water_resistivity: ArrayLike,
        saturation: ArrayLike = 1.0,
    ) -> ArchieModel:
        """Find the exponents from samples.

        Parameters
        ----------
        %(porosity)s
        %(resistivity)s
        %(water)s
        %(saturation)s

        Returns
        -------
        ArchieModel
            The fitted object.
        """
        self._frame(
            2,
            porosity=porosity,
            resistivity=resistivity,
            water_resistivity=water_resistivity,
            saturation=saturation,
        )
        log: list[str] = []
        phi, rock, water, wet = self.data_.to_numpy().T
        parameters = [Parameter("cementation", 2.0, 1.0)]
        if self.tortuosity is None:
            parameters.append(Parameter("tortuosity", 1.0, 1.0))
        exponent = _saturation_exponent(self, wet, parameters, log)
        names = [p.name for p in parameters]

        def predict(values: NDArray) -> NDArray:
            known = dict(zip(names, values, strict=True))
            return np.log(
                archie(
                    phi,
                    water,
                    saturation=wet,
                    **self._constants(exponent) | known,
                )
            )

        found = self._solve(
            predict,
            np.log(rock),
            np.full(len(rock), self.error),
            parameters,
            [[p.expected for p in parameters]],
            log,
        )
        known = self._constants(exponent) | dict(
            zip(names, map(float, found), strict=True)
        )
        self.tortuosity_ = known["tortuosity"]
        self.cementation_ = known["cementation"]
        self.saturation_exponent_ = known["saturation_exponent"]
        if not 1.2 <= self.cementation_ <= 3:
            log.append(
                f"The cementation exponent {self.cementation_:.2f} "
                "is unusual. Clay or fractures can explain it, and "
                "Archie's law does not describe them."
            )
        return self._finish(log)

    def _constants(self, exponent: float) -> dict[str, float]:
        return {
            "tortuosity": self.tortuosity or 1.0,
            "cementation": 2.0,
            "saturation_exponent": exponent,
        }

    @with_docs(_DOCS)
    def predict(
        self,
        porosity: ArrayLike,
        water_resistivity: ArrayLike,
        saturation: ArrayLike = 1.0,
    ) -> Any:
        """Return the resistivity of the rock (ohm.m).

        Parameters
        ----------
        %(porosity)s
        %(water)s
        %(saturation)s
        """
        self._check_fitted()
        return archie(
            porosity,
            water_resistivity,
            saturation=saturation,
            tortuosity=self.tortuosity_,
            cementation=self.cementation_,
            saturation_exponent=self.saturation_exponent_,
        )

    @with_docs(_DOCS)
    def porosity(
        self,
        resistivity: ArrayLike,
        water_resistivity: ArrayLike,
        saturation: ArrayLike = 1.0,
    ) -> Any:
        """Return the porosity, from 0 to 1.

        It is missing (NaN) where the rock conducts more than its
        water, because Archie's law can not explain it.

        Parameters
        ----------
        %(resistivity)s
        %(water)s
        %(saturation)s
        """
        self._check_fitted()
        wet = _fraction(saturation, "saturation")
        ratio = self._ratio(resistivity, water_resistivity)
        full = ratio * wet**self.saturation_exponent_
        return _possible(full ** (-1 / self.cementation_))

    @with_docs(_DOCS)
    def saturation(
        self,
        resistivity: ArrayLike,
        water_resistivity: ArrayLike,
        porosity: ArrayLike,
    ) -> Any:
        """Return the water saturation, from 0 to 1.

        It is missing (NaN) where the rock conducts more than a full
        one would.

        Parameters
        ----------
        %(resistivity)s
        %(water)s
        %(porosity)s
        """
        self._check_fitted()
        phi = _fraction(porosity, "porosity")
        ratio = self._ratio(resistivity, water_resistivity)
        index = ratio * phi**self.cementation_
        return _possible(index ** (-1 / self.saturation_exponent_))

    def _ratio(self, rock: ArrayLike, water: ArrayLike) -> Any:
        return _positive(rock, "resistivity") / (
            self.tortuosity_ * _positive(water, "water_resistivity")
        )


@register(
    "rock.waxman_smits",
    summary="Resistivity of a rock with clay",
    assumptions=(
        "The mobility of the ions of the clay is one constant, fitted "
        "on the samples. The paper makes it depend on the salinity."
    ),
    reference=_WAXMAN,
)
@with_docs(_DOCS)
class WaxmanSmitsModel(CurveModel, _RockModel):
    """Fit the Waxman-Smits law on samples of rock with clay.

    The conductivity is ``porosity**m * saturation**n * (water + B *
    Qv / saturation)``. The part ``B * Qv`` comes from the clay.

    Parameters
    ----------
    saturation_exponent : float, optional
        ``n``. By default, it is fitted when the saturation changes
        between the samples, and is 2 otherwise.
    %(error)s
    %(verbose)s

    Attributes
    ----------
    cementation_ : float
        ``m``, for the rock without the effect of its clay.
    ion_mobility_ : float
        ``B``, in S/m for one unit of ``cation_exchange``.
    saturation_exponent_ : float
        ``n``.
    %(intervals)s
    %(attributes)s

    See Also
    --------
    ArchieModel : For rocks without clay.
    """

    _kind = "Waxman-Smits law"
    _results = {
        "cementation": "",
        "ion_mobility": "",
        "saturation_exponent": "",
        "misfit": "",
    }

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        **_RockModel._parameter_constraints,
        "saturation_exponent": [*POSITIVE, None],
    }

    def __init__(
        self,
        *,
        saturation_exponent: float | None = None,
        error: float = 0.05,
        verbose: int | bool | None = None,
    ) -> None:
        self.saturation_exponent = saturation_exponent
        self.error = error
        self.verbose = verbose

    @with_docs(_DOCS)
    def fit(
        self,
        porosity: ArrayLike,
        resistivity: ArrayLike,
        water_resistivity: ArrayLike,
        cation_exchange: ArrayLike,
        saturation: ArrayLike = 1.0,
    ) -> WaxmanSmitsModel:
        """Find the parameters from samples.

        Parameters
        ----------
        %(porosity)s
        %(resistivity)s
        %(water)s
        cation_exchange : array-like
            ``Qv``, cation exchange capacity for each volume of pores,
            usually in meq/cm3.
        %(saturation)s

        Returns
        -------
        WaxmanSmitsModel
            The fitted object.
        """
        self._frame(
            3,
            porosity=porosity,
            resistivity=resistivity,
            water_resistivity=water_resistivity,
            cation_exchange=cation_exchange,
            saturation=saturation,
        )
        phi, rock, water, clay, wet = self.data_.to_numpy().T
        if not clay.any():
            raise SurveyError(
                "`cation_exchange` is zero in all the samples. Use "
                "ArchieModel."
            )
        log: list[str] = []
        parameters = [
            Parameter("cementation", 2.0, 1.0),
            Parameter("ion_mobility", 2.0, 2.0),
        ]
        exponent = _saturation_exponent(self, wet, parameters, log)

        def predict(values: NDArray) -> NDArray:
            m, mobility, n = (*values, exponent)[:3]
            return np.log(
                _shaly(phi, water, clay, wet, m, mobility, n)
            )

        found = self._solve(
            predict,
            np.log(rock),
            np.full(len(rock), self.error),
            parameters,
            [
                [2.0, mobility, *[2.0] * (len(parameters) - 2)]
                for mobility in (0.3, 3.0)
            ],
            log,
        )
        self.cementation_, self.ion_mobility_ = map(float, found[:2])
        self.saturation_exponent_ = float((*found, exponent)[2])
        return self._finish(log)

    @with_docs(_DOCS)
    def predict(
        self,
        porosity: ArrayLike,
        water_resistivity: ArrayLike,
        cation_exchange: ArrayLike,
        saturation: ArrayLike = 1.0,
    ) -> Any:
        """Return the resistivity of the rock (ohm.m).

        Parameters
        ----------
        %(porosity)s
        %(water)s
        cation_exchange : array-like
            In the unit of ``fit``.
        %(saturation)s
        """
        self._check_fitted()
        return _shaly(
            _fraction(porosity, "porosity"),
            _positive(water_resistivity, "water_resistivity"),
            np.asarray(cation_exchange, dtype=float),
            _fraction(saturation, "saturation"),
            self.cementation_,
            self.ion_mobility_,
            self.saturation_exponent_,
        )


@register(
    "rock.surface_conductivity",
    summary="Formation factor and surface conductivity of a rock",
    assumptions=(
        "One rock measured with several waters. The surface "
        "conductivity does not change with the water."
    ),
)
@with_docs(_DOCS)
class SurfaceConductivityModel(_RockModel):
    """Separate the current of the pores from that of the grains.

    One sample is measured with waters of different salinities. Its
    conductivity is ``water / F + surface``.

    Parameters
    ----------
    %(error)s
    %(verbose)s

    Attributes
    ----------
    formation_factor_ : float
        ``F``, the true one, without the effect of the grains.
    surface_conductivity_ : float
        In S/m, zero or more.
    %(attributes)s

    Examples
    --------
    >>> from watex.petrophysics import SurfaceConductivityModel
    >>> water = [0.5, 2, 10, 50]
    >>> rock = [1 / (1 / w / 12 + 0.002) for w in water]
    >>> model = SurfaceConductivityModel().fit(rock, water)
    >>> round(model.formation_factor_, 1)
    12.0
    """

    _kind = "Surface conductivity"
    _results = {
        "formation_factor": "",
        "surface_conductivity": "S/m",
        "misfit": "",
    }

    def __init__(
        self, *, error: float = 0.05, verbose: int | bool | None = None
    ) -> None:
        self.error = error
        self.verbose = verbose

    @with_docs(_DOCS)
    def fit(
        self,
        resistivity: ArrayLike,
        water_resistivity: ArrayLike,
    ) -> SurfaceConductivityModel:
        """Find the two parts from one sample and several waters.

        Parameters
        ----------
        %(resistivity)s
        %(water)s

        Returns
        -------
        SurfaceConductivityModel
            The fitted object.
        """
        error = self.error
        self._frame(
            2,
            resistivity=resistivity,
            water_resistivity=water_resistivity,
        )
        rock, water = self.data_.to_numpy().T
        if np.ptp(water) == 0:
            raise SurveyError(
                "The waters must have different resistivities."
            )
        log: list[str] = []
        # Relative errors: every row is divided by the measured value.
        sides = np.column_stack([rock / water, rock])
        (slope, surface), _ = nnls(sides, np.ones(len(rock)))
        if slope <= 0:
            raise SurveyError(
                "The rock does not conduct more when its water does. "
                "Check the samples."
            )
        if surface == 0:
            log.append(
                "No surface conductivity was found. Archie's law is "
                "enough for this rock."
            )
        self.formation_factor_ = float(1 / slope)
        self.surface_conductivity_ = float(surface)
        gap = np.log(rock * (slope / water + surface))
        self.misfit_ = float(np.sqrt(np.mean((gap / error) ** 2)))
        return self._finish(log)

    @with_docs(_DOCS)
    def predict(self, water_resistivity: ArrayLike) -> Any:
        """Return the resistivity of the rock (ohm.m).

        Parameters
        ----------
        %(water)s
        """
        self._check_fitted()
        water = _positive(water_resistivity, "water_resistivity")
        return 1 / (
            1 / (water * self.formation_factor_)
            + self.surface_conductivity_
        )


def _shaly(
    phi: Any, water: Any, clay: Any, wet: Any, m: Any, b: Any, n: Any
) -> Any:
    return 1 / (phi**m * wet**n * (1 / water + b * clay / wet))


def _saturation_exponent(
    model: Any,
    wet: NDArray,
    parameters: list[Parameter],
    log: list[str],
) -> float:
    """Fit the exponent if the samples can tell it."""
    if model.saturation_exponent is not None:
        return float(model.saturation_exponent)
    if np.ptp(wet) > 0:
        parameters.append(Parameter("saturation_exponent", 2.0, 0.5))
    elif wet[0] < 1:
        log.append(
            "The saturation is the same in all the samples, so its "
            "exponent was set to 2."
        )
    return 2.0


def _fraction(values: ArrayLike, name: str) -> NDArray:
    values = np.asarray(values, dtype=float)
    if not ((values > 0) & (values <= 1)).all():
        hint = (
            " Divide percentages by 100." if (values > 1).any() else ""
        )
        raise ValidationError(
            f"`{name}` must be a fraction above 0 and up to 1.{hint}"
        )
    return values


def _positive(values: ArrayLike, name: str) -> NDArray:
    values = np.asarray(values, dtype=float)
    if not (values > 0).all():
        raise ValidationError(f"`{name}` must be positive.")
    return values


def _possible(values: NDArray) -> Any:
    """Keep the fractions. Just above 1 is the noise of the data."""
    kept = np.where(values <= 1 + _NOISE, values, np.nan)
    return np.minimum(kept, 1)[()]
