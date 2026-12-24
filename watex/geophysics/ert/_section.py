from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd

from ...api.docs import SHARED_DOCS
from ...api.progress import current_tracker
from ...api.registry import Reference, register
from ...api.typing import ArrayLike, NDArray, Stations, SurveyLike
from ...base import BaseSurveyModel
from ...compat.sklearn import (
    COUNT,
    FRACTION,
    POSITIVE,
    YES_NO,
    StrOptions,
)
from ...decorators import with_docs
from ...exceptions import (
    ConvergenceWarning,
    SurveyError,
    ValidationError,
)
from ...forward import SOLVERS, make_solver
from ...inversion import invert_smooth
from ...io import read_ert
from ...mesh import Mesh2D
from ...survey import ElectricalSurvey
from ._blocks import make_blocks
from ._explore import SectionExplorer

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

_STYLES = ("smooth", "blocky")
# More measurements than this repeat each other, and are slow.
_MANY = 5000
# Fewer than this can not make a section.
_FEW = 10
# A measurement with less weight than this does not fit the others.
_DOUBT = 0.5


@register(
    "ert.inversion",
    summary="Resistivity section from many electrodes",
    status="experimental",
    assumptions=(
        "The ground does not change across the line. Many sections "
        "can explain the same data: this one is the smoothest. "
        "Details fade with depth."
    ),
    reference=Reference(
        authors=("Loke, M. H.", "Barker, R. D."),
        year=1996,
        title=(
            "Rapid least-squares inversion of apparent resistivity "
            "pseudosections by a quasi-Newton method"
        ),
        journal="Geophysical Prospecting",
        volume="44",
        pages="131-152",
        doi="10.1111/j.1365-2478.1996.tb00142.x",
    ),
)
@with_docs(SHARED_DOCS)
class ERT(SectionExplorer, BaseSurveyModel):
    """Find the resistivity section under a line of electrodes.

    Parameters
    ----------
    style : {"smooth", "blocky"}, default="smooth"
        ``"smooth"`` for gradual changes. ``"blocky"`` for sharp
        limits, such as fresh rock under a weathered layer.
    robust : bool, default=True
        Give less weight to measurements that do not fit the others.
    error : float, default=0.03
        Usual error of the measurements, as a part of their value.
        The errors of the file are used where they are larger: no
        section explains real data better than this.
    flatness : float, default=1.0
        More than 1 for horizontal layers, less than 1 for vertical
        structures such as dikes and fractures.
    depth : float, optional
        Depth of the section (m). By default, 1.5 times the deepest
        measurement.
    max_iter : int, default=10
        Largest number of iterations.
    %(solver)s
    %(verbose)s

    Attributes
    ----------
    section_ : DataFrame
        One row for each block: ``x``, ``depth`` and ``elevation`` of
        its center (m), ``resistivity`` (ohm.m), and ``coverage``: how
        much the data depend on it, 1 for the best block.
    misfit_ : float
        Usual difference between the data and the section (%%), as the
        RMS error of Res2dinv. Doubtful measurements count less.
    abs_error_ : float
        Mean absolute difference (%%), with all the measurements.
    n_data_ : int
        Measurements used.
    n_doubtful_ : int
        Measurements that do not fit the others and count less.
    n_iter_ : int
        Iterations done.
    survey_ : ElectricalSurvey
        The measurements used.
    predicted_ : ndarray
        Apparent resistivity that the section gives (ohm.m).
    weight_ : ndarray
        Weight of each measurement, 1 for a good one.
    mesh_ : Mesh2D
        The mesh of the calculation.
    sections_ : ndarray of shape (n_sections, n_blocks)
        After :meth:`explore`: many sections that explain the data
        (ohm.m). ``section_`` then has ``low``, ``median`` and
        ``high`` too.
    fit_log_ : list of str
        What WATex decided, and what to check.

    Examples
    --------
    >>> import watex as wx
    >>> plan = wx.make_survey("wenner", n_electrodes=16)
    >>> mesh = wx.Mesh2D.from_survey(plan)
    >>> rho = mesh.fill(300)
    >>> rho[mesh.box(depth=(0, 5))] = 50
    >>> line = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)
    >>> ert = wx.ERT().fit(line)
    >>> bool(ert.misfit_ < 5)
    True
    """

    _kind = "Electrical resistivity tomography"
    _reader = staticmethod(read_ert)
    _results = {
        "misfit": "%",
        "abs_error": "%",
        "n_data": "",
        "n_doubtful": "",
        "n_iter": "",
    }

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "style": [StrOptions(_STYLES)],
        "robust": YES_NO,
        "error": FRACTION,
        "flatness": POSITIVE,
        "depth": [*POSITIVE, None],
        "max_iter": COUNT,
        "solver": [StrOptions(SOLVERS)],
    }

    def __init__(
        self,
        *,
        style: str = "smooth",
        robust: bool = True,
        error: float = 0.03,
        flatness: float = 1.0,
        depth: float | None = None,
        max_iter: int = 10,
        solver: str = "watex",
        verbose: int | bool | None = None,
    ) -> None:
        self.style = style
        self.robust = robust
        self.error = error
        self.flatness = flatness
        self.depth = depth
        self.max_iter = max_iter
        self.solver = solver
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        data: SurveyLike | ElectricalSurvey,
        *,
        topography: SurveyLike | None = None,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> ERT:
        """Find the section.

        Parameters
        ----------
        data : ElectricalSurvey, str, path-like or DataFrame
            The survey, or a file that :func:`~watex.read_ert` reads.
        topography : str, path-like or DataFrame, optional
            A table with ``x`` and ``elevation`` (m).
        %(columns)s
        %(sheet)s

        Returns
        -------
        ERT
            The fitted object.
        """
        log, converged, _ = self._find(
            data, topography, columns, sheet
        )
        self._warn(converged)
        return self._finish(log)

    def _find(
        self,
        data: SurveyLike | ElectricalSurvey,
        topography: SurveyLike | None,
        columns: Mapping[str, str] | None,
        sheet: str | int | None,
    ) -> tuple[list[str], bool, NDArray]:
        """Find the resistivity. Return the log and derivatives."""
        if isinstance(data, ElectricalSurvey):
            survey = data
            if topography is not None:
                raise ValidationError(
                    "This survey has its own topography. Give it to "
                    "read_ert instead."
                )
            self._name = ""
        else:
            survey = read_ert(
                data,
                topography=topography,
                columns=columns,
                sheet=sheet,
            )
            named = isinstance(data, (str, Path))
            self._name = Path(data).stem if named else ""
        log = list(survey.log)
        self._check_survey(survey)
        survey = _usable(survey, log)

        tracker = current_tracker()
        with tracker.stage("mesh and solver"):
            mesh = Mesh2D.from_survey(survey, depth=self.depth)
            solver = make_solver(self.solver, mesh, survey)
        unit = float(np.median(np.diff(survey.electrodes["x"])))
        blocks = make_blocks(mesh, unit / 2, self.flatness)
        # With topography, only the mesh knows the geometric factor.
        measured = (
            survey.data["resistance"].to_numpy()
            * solver.geometric_factor
        )
        observed = np.log(measured)
        if "error" in survey.data:
            error = np.maximum(survey.data["error"], self.error)
            error = error.to_numpy()
        else:
            error = np.full(len(survey), float(self.error))

        def derive(model: NDArray) -> tuple[NDArray, NDArray]:
            response, change = solver.sensitivity(
                np.exp(model)[blocks.cell], blocks.cell
            )
            return np.log(response), change

        def predict(model: NDArray) -> NDArray:
            response = solver.response(np.exp(model)[blocks.cell])
            # An extreme step can give a wrong sign. It is not a
            # number then, and the inversion tries a shorter step.
            with np.errstate(invalid="ignore"):
                return np.log(response)

        size = blocks.links.shape[1]
        tracker.info(f"{len(survey)} measurements, {size} blocks")
        tracker.debug(f"{len(blocks.cell)} cells in the mesh")
        found = invert_smooth(
            predict,
            derive,
            observed,
            error=error,
            links=blocks.links,
            start=np.full(size, np.median(observed)),
            robust=self.robust,
            blocky=self.style == "blocky",
            max_iter=self.max_iter,
        )
        left = found.predicted - observed
        self.survey_, self.mesh_ = survey, mesh
        self.measured_, self.predicted_ = (
            measured,
            np.exp(found.predicted),
        )
        self.weight_ = found.weight
        self.misfit_ = float(
            100 * np.sqrt(np.average(left**2, weights=found.weight))
        )
        self.abs_error_ = float(100 * np.expm1(np.mean(np.abs(left))))
        self.n_data_ = len(survey)
        self.n_doubtful_ = int((found.weight < _DOUBT).sum())
        self.n_iter_ = len(found.history)
        self.blocks_ = blocks
        self._solver, self._error = solver, error
        # Those of an earlier fit are not for this line.
        vars(self).pop("sections_", None)
        self.section_ = self._table(
            found.model, found.change / error[:, None]
        )
        self._explain(log)
        return log, found.converged, found.change

    def _check_survey(self, survey: ElectricalSurvey) -> None:
        if "resistivity" not in survey.data:
            raise SurveyError(
                "This survey has no measurements. Add them with "
                "with_data(resistivity=...)."
            )

    def _warn(self, converged: bool) -> None:
        if not converged:
            warnings.warn(
                f"The section still changed after {self.max_iter} "
                "iterations. Increase `max_iter`.",
                ConvergenceWarning,
                stacklevel=4,
            )

    def _table(self, model: NDArray, change: NDArray) -> pd.DataFrame:
        x, depth = self.blocks_.centers
        ground = np.interp(x, self.mesh_.x, self.mesh_.elevation)
        area = np.outer(
            np.diff(self.blocks_.depth), np.diff(self.blocks_.x)
        ).ravel()
        seen = np.sqrt((change**2).sum(axis=0)) / area
        return pd.DataFrame(
            {
                "x": x,
                "depth": depth,
                "elevation": ground - depth,
                "resistivity": np.exp(model),
                "coverage": seen / seen.max(),
            }
        )

    def _explain(self, log: list[str]) -> None:
        part = self.n_doubtful_ / self.n_data_
        if part > 0.1:
            log.append(
                f"{part:.0%} of the measurements do not fit the "
                "others. Look at them with plot('misfit')."
            )
        if self.abs_error_ > 15:
            log.append(
                "The section does not explain the data well. Check "
                "the array, the contacts of the electrodes, and if "
                "there are cables or pipes."
            )

    @with_docs(SHARED_DOCS)
    def plot(
        self,
        kind: str | Sequence[str] = "section",
        ax: Axes | Sequence[Axes] | None = None,
        *,
        levels: ArrayLike | None = None,
        title: str | None = None,
        stations: Stations = False,
    ) -> Axes | Figure:
        """Draw the section and the measurements.

        Parameters
        ----------
        kind : str or list of str, default="section"
            ``"section"`` for the ground; ``"measured"`` or
            ``"calculated"`` for the apparent resistivity;
            ``"misfit"``, to find bad measurements; or
            ``"coverage"``. After :meth:`explore`: ``"low"``,
            ``"median"``, ``"high"`` and ``"uncertainty"``. Give
            a list to draw several of them in one figure, such as
            ``["measured", "section"]``. ``"all"`` draws the measured,
            the calculated and the section, as Res2dinv does.
        ax : matplotlib Axes or sequence of them, optional
            Axes to draw on, one for each view. New ones are created
            by default.
        %(levels)s
        title : str, optional
            Name of the line. By default, that of the file.
        %(stations)s

        Returns
        -------
        matplotlib Axes for one view, Figure for several
        """
        from . import _plot

        self._check_fitted()
        return _plot.draw_views(
            self,
            _plot.VIEWS,
            _plot.ALL,
            kind,
            ax,
            levels,
            title,
            stations,
        )

    @with_docs(SHARED_DOCS)
    def plot_chance(
        self,
        ax: Axes | None = None,
        *,
        above: float | None = None,
        below: float | None = None,
        value: str = "resistivity",
        title: str | None = None,
        stations: Stations = False,
    ) -> Axes:
        """Draw the chance that the ground is above or below a value.

        Call :meth:`explore` first.

        Parameters
        ----------
        %(ax)s
        above, below : float, optional
            One of them, or both for a range.
        value : str, default="resistivity"
            As in :meth:`chance`.
        title : str, optional
            Name of the line. By default, that of the file.
        %(stations)s

        Returns
        -------
        matplotlib Axes
        """
        from . import _plot

        view = _plot.chance_view(
            self.chance(above=above, below=below, value=value),
            above,
            below,
            value,
        )
        return _plot.draw_views(
            self,
            {"chance": view},
            (),
            "chance",
            ax,
            None,
            title,
            stations,
        )


def _usable(
    survey: ElectricalSurvey, log: list[str]
) -> ElectricalSurvey:
    """Remove what an inversion can not use."""
    good = (survey.data["resistivity"] > 0).to_numpy()
    if not good.all():
        log.append(
            f"{(~good).sum()} measurement(s) with a negative or zero "
            "resistivity were left out. They are often noise or a bad "
            "contact."
        )
        survey = survey.select(good)
    if len(survey) > _MANY:
        every = len(survey)
        survey = survey.independent()
        log.append(
            f"{len(survey)} of the {every} measurements were used. "
            "The others are sums of these."
        )
    if len(survey) < _FEW:
        raise SurveyError(
            f"{len(survey)} usable measurements are not enough for a "
            f"section. At least {_FEW} are needed."
        )
    return survey
