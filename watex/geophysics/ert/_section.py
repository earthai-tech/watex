from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd

from ...api.docs import SHARED_DOCS
from ...api.progress import current_tracker
from ...api.registry import Reference, register
from ...api.typing import (
    ArrayLike,
    NDArray,
    PathLike,
    Stations,
    SurveyLike,
)
from ...base import BaseSurveyModel
from ...compat.sklearn import (
    COUNT,
    FRACTION,
    NOT_NEGATIVE,
    POSITIVE,
    SEED,
    YES_NO,
    StrOptions,
    check_params,
    validate_params,
)
from ...decorators import with_docs
from ...exceptions import (
    ConvergenceWarning,
    SurveyError,
    ValidationError,
)
from ...forward import SOLVERS, make_solver
from ...inversion import Tuning, invert_smooth
from ...io import read_ert
from ...mesh import Mesh2D
from ...survey import ElectricalSurvey
from ...survey._survey import WEAK
from ._blocks import Blocks, make_blocks, true_places
from ._checks import draw_blocks, draw_errors, draw_progress
from ._explore import SectionExplorer
from ._settings import SectionSettings, SettingsLike

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

_STYLES = ("smooth", "blocky", "sharp")
# With ``error="auto"``, no measurement is better than this. Below it,
# the mesh and the places of the electrodes count more.
_BEST = 0.01
# The sharp style and the automatic error need more iterations.
_LONGER = 3
# From this error, say that it may hide a part of the measurements.
_LARGE = 0.04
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
    style : {"smooth", "blocky", "sharp"}, default="smooth"
        ``"smooth"`` for gradual changes. ``"blocky"`` for sharp
        limits, such as fresh rock under a weathered layer.
        ``"sharp"`` for few limits of any contrast: the best choice
        for a strong rock at the bottom of the section.
    robust : bool, default=True
        Give less weight to measurements that do not fit the others.
    error : float or "auto", default=0.03
        Usual error of the measurements, as a part of their value.
        The errors of the file are used where they are larger: no
        section explains real data better than this. With a value too
        large, the section loses the deep layers. ``"auto"`` finds it
        from the measurements, from 0.01 up.
    flatness : float, default=1.0
        More than 1 for horizontal layers, less than 1 for vertical
        structures such as dikes and fractures.
    depth : float, optional
        Depth of the section (m). By default, 1.5 times the deepest
        measurement.
    max_iter : int, default=10
        Largest number of iterations. ``style="sharp"`` and
        ``error="auto"`` do up to three times more.
    settings : SectionSettings, dict or path-like, optional
        Finer settings: the blocks, the hills, known zones, a fast
        inversion. See :class:`~watex.SectionSettings`.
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
    error_ : float
        Error of the measurements that was used, or found with
        ``"auto"`` (%%).
    abs_error_ : float
        Mean absolute difference (%%), with all the measurements.
    n_data_ : int
        Measurements used.
    n_doubtful_ : int
        Measurements that do not fit the others and count less.
    n_iter_ : int
        Iterations done.
    steps_ : ndarray of shape (n_iter, n_blocks)
        Resistivity of the blocks after each iteration (ohm.m).
    history_ : ndarray
        RMS after each iteration (%%), as ``misfit_``.
    differences_ : ndarray
        Difference between each measurement and the section (%%).
    settings_ : SectionSettings
        The finer settings used.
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
        "error": [*FRACTION, StrOptions(["auto"])],
        "flatness": POSITIVE,
        "depth": [*POSITIVE, None],
        "max_iter": COUNT,
        # SectionSettings checks them.
        "settings": "no_validation",
        "solver": [StrOptions(SOLVERS)],
    }

    def __init__(
        self,
        *,
        style: str = "smooth",
        robust: bool = True,
        error: float | str = 0.03,
        flatness: float = 1.0,
        depth: float | None = None,
        max_iter: int = 10,
        settings: SettingsLike = None,
        solver: str = "watex",
        verbose: int | bool | None = None,
    ) -> None:
        self.style = style
        self.robust = robust
        self.error = error
        self.flatness = flatness
        self.depth = depth
        self.max_iter = max_iter
        self.settings = settings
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

        settings = SectionSettings.make(self.settings)
        chosen = len(settings.zones)
        settings = settings.with_known(survey)
        tracker = current_tracker()
        with tracker.stage("mesh and solver"):
            mesh, blocks = self._cut(survey, settings)
            solver = make_solver(self.solver, mesh, survey)
        # With topography, only the mesh knows the geometric factor.
        measured = (
            survey.data["resistance"].to_numpy()
            * solver.geometric_factor
        )
        observed = np.log(measured)
        auto = self.error == "auto"
        least = _BEST if auto else float(self.error)
        if "error" in survey.data:
            error = np.maximum(survey.data["error"], least)
            error = error.to_numpy()
        else:
            error = np.full(len(survey), least)

        # An extreme step can give a wrong sign. It is not a number
        # then, and the inversion tries a shorter step.
        def derive(model: NDArray) -> tuple[NDArray, NDArray]:
            response, change = solver.sensitivity(
                np.exp(model)[blocks.cell], blocks.cell
            )
            with np.errstate(invalid="ignore"):
                return np.log(response), change

        def predict(model: NDArray) -> NDArray:
            response = solver.response(np.exp(model)[blocks.cell])
            with np.errstate(invalid="ignore"):
                return np.log(response)

        held, value, doubt = _known_blocks(
            blocks, mesh, settings, log, chosen
        )
        size = blocks.links.shape[1]
        middle = np.median(observed)
        if settings.start is not None:
            middle = np.log(settings.start)
        bounds = None
        if settings.bounds is not None:
            bounds = tuple(np.log(settings.bounds))
            middle = np.clip(middle, *bounds)
        tracker.info(f"{len(survey)} measurements, {size} blocks")
        tracker.debug(f"{len(blocks.cell)} cells in the mesh")
        self._held = held
        found = invert_smooth(
            *self._hold(predict, derive),
            np.append(observed, value),
            error=np.append(error, doubt),
            links=blocks.links,
            start=np.full(size, middle),
            robust=self.robust,
            blocky=self.style == "blocky",
            max_iter=self._limit,
            tuning=Tuning(
                n_known=len(held),
                cooling=settings.cooling,
                careful=self._careful,
                sharpness=settings.sharpness
                if self.style == "sharp"
                else None,
                edge=np.log1p(settings.edge),
                apart=blocks.apart if self.style == "sharp" else None,
                scale=settings.smoothing,
                bounds=bounds,
                enough=settings.enough and settings.enough / 100,
            ),
        )
        # The known values are not measurements.
        real = slice(len(observed))
        change, weight = found.change[real], found.weight[real]
        found_data = found.predicted[real]
        left = found_data - observed
        self.survey_, self.mesh_ = survey, mesh
        self.measured_, self.predicted_ = (
            measured,
            np.exp(found_data),
        )
        self.weight_ = weight
        self.misfit_ = float(
            100 * np.sqrt(np.average(left**2, weights=weight))
        )
        self.abs_error_ = float(100 * np.expm1(np.mean(np.abs(left))))
        self.n_data_ = len(survey)
        self.n_doubtful_ = int((weight < _DOUBT).sum())
        self.n_iter_ = len(found.history)
        self.steps_ = np.exp(np.array(found.models))
        self.blocks_, self.settings_ = blocks, settings
        if auto:
            # The section shows how large the errors really are.
            error = np.maximum(error, self.misfit_ / 100)
        self.error_ = float(100 * np.median(error))
        self._solver, self._error = solver, error
        self._known = value, doubt
        # The weight changes at each iteration, so does this RMS.
        self.history_ = 100 * np.array(found.sizes)
        self.differences_ = 100 * np.abs(np.expm1(-left))
        # Those of an earlier fit are not for this line.
        vars(self).pop("sections_", None)
        self.section_ = self._table(
            found.model, change / error[:, None]
        )
        self._explain(log)
        return log, found.converged, change

    @property
    def _careful(self) -> bool:
        return self.style == "sharp" or self.error == "auto"

    @property
    def _limit(self) -> int:
        """Largest number of iterations."""
        return self.max_iter * (_LONGER if self._careful else 1)

    def _cut(
        self, survey: ElectricalSurvey, settings: SectionSettings
    ) -> tuple[Mesh2D, Blocks]:
        """Cut the ground in cells and in blocks."""
        mesh = _make_mesh(survey, self.depth, settings)
        width = settings.block_width * survey.spacing
        return mesh, make_blocks(
            mesh,
            width,
            self.flatness,
            settings,
            even=survey.depth.max(),
        )

    def _hold(
        self, predict: Callable, derive: Callable
    ) -> tuple[Callable, Callable]:
        """Add the blocks that are known to the data."""
        held = self._held
        if not len(held):
            return predict, derive

        def more(model: NDArray) -> NDArray:
            return np.append(predict(model), model[held])

        def derive_more(model: NDArray) -> tuple[NDArray, NDArray]:
            response, change = derive(model)
            rows = np.eye(len(model))[held]
            return (
                np.append(response, model[held]),
                np.vstack([change, rows]),
            )

        return more, derive_more

    def _check_survey(self, survey: ElectricalSurvey) -> None:
        if "resistivity" not in survey.data:
            raise SurveyError(
                "This survey has no measurements. Add them with "
                "with_data(resistivity=...)."
            )

    def _warn(self, converged: bool) -> None:
        if not converged:
            warnings.warn(
                f"The section still changed after {self._limit} "
                "iterations. Increase `max_iter`.",
                ConvergenceWarning,
                stacklevel=4,
            )

    def _table(self, model: NDArray, change: NDArray) -> pd.DataFrame:
        x, depth = true_places(self.blocks_, self.mesh_)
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
        if (
            self.error != "auto"
            and self.error >= _LARGE
            and self.misfit_ < 110 * self.error
        ):
            log.append(
                f"The section stops at the error of {self.error:.0%} "
                "that you gave. If the measurements are better than "
                "this, it hides deep layers: try error='auto'."
            )
        if self.abs_error_ > 15:
            log.append(
                "The section does not explain the data well. Check "
                "the array, the contacts of the electrodes, and if "
                "there are cables or pipes."
            )

    def _source(self) -> Any:
        """Return the data that ``fit`` can take again."""
        return self.survey_

    def refine(
        self,
        boreholes: Mapping[float, float] | pd.DataFrame | None = None,
        *,
        soundings: Mapping[float, Any] | None = None,
        rock: float | None = None,
        reach: float | None = None,
        data: Any = None,
    ) -> ERT:
        """Invert the line again, with the known depths of the rock.

        The deepest measurements see little of the rock, so the usual
        section shows it too weak, too deep, or not at all. A borehole
        gives the limit that the measurements can not find. The
        section can then change suddenly at this depth.

        Parameters
        ----------
        boreholes : mapping or DataFrame, optional
            Depth of the rock (m) at some distances along the line,
            such as ``{120: 38.5, 430: 44}``. A table needs the
            columns ``x``, and ``rock_depth`` or ``weathered``; it can
            also have the ``resistivity`` of the rock.
        soundings : mapping, optional
            Fitted :class:`~watex.VerticalSounding` at some distances,
            such as ``{250: sounding}``. The last layer is the rock.
            Its depth is less sure than that of a borehole.
        rock : float, optional
            Usual resistivity of the rock (ohm.m), if you know it. The
            section stays near it at the boreholes, within a factor of
            about 1.5. By default, only the depth is given.
        reach : float, optional
            Distance (m) on each side of a place where its depth is
            still used. By default, 10 electrode spacings. Two places
            that are closer than twice this distance are joined.
        data : optional
            The data of ``fit``. Only :class:`~watex.SSIP` needs them
            again.

        Returns
        -------
        ERT
            A new model of the same class. This one does not change.
            ``guides_`` has the depths used, and the resistivity of
            the rock ``before`` and ``after`` (ohm.m).

        Notes
        -----
        A wrong depth often leaves the RMS as it is, because the
        measurements do not decide there. A good RMS is therefore not
        a proof that the depth is right.

        See Also
        --------
        plot_lines : Compare the two sections with the same colors.

        Examples
        --------
        >>> import watex as wx
        >>> plan = wx.make_survey("wenner", n_electrodes=24)
        >>> mesh = wx.Mesh2D.from_survey(plan)
        >>> rho = mesh.fill(2000)
        >>> rho[mesh.box(depth=(0, 8))] = 60
        >>> ground = wx.Ground2D(mesh, rho)
        >>> ert = wx.ERT().fit(ground.simulate(plan, random_state=0))
        >>> better = ert.refine({40: 8, 75: 8})
        >>> rock = better.guides_
        >>> bool((rock["after"] > rock["before"]).all())
        True
        """
        from ._refine import read_known, refine_section

        self._check_fitted()
        check_params(
            {"rock": [*POSITIVE, None], "reach": [*POSITIVE, None]},
            {"rock": rock, "reach": reach},
        )
        return refine_section(
            self,
            self._source() if data is None else data,
            read_known(boreholes, soundings, rock),
            reach,
        )

    @validate_params(
        {
            "most": [*POSITIVE, None],
            "keep_neighbors": ["boolean"],
            "rounds": COUNT,
        }
    )
    def trim(
        self,
        most: float | None = None,
        *,
        keep_neighbors: bool = True,
        rounds: int = 3,
    ) -> ERT:
        """Leave out what no ground explains, and invert again.

        A bad contact or a weak voltage gives a value that no ground
        explains. A few of them make most of a high RMS. This is the
        work done with the RMS error statistics of Res2dinv.

        Parameters
        ----------
        most : float, optional
            Largest difference (%) with the section. By default, 5
            times the usual difference of the line, and at least 10.
        keep_neighbors : bool, default=True
            Keep a value over the limit when a neighbor is over it on
            the same side, because the ground can be the cause.
        rounds : int, default=3
            Largest number of times to leave out and invert again.

        Returns
        -------
        ERT
            A new model of the same class. This one does not change.
            ``left_out_`` is the table of the measurements left out,
            by row of this survey, with their ``difference`` (%).

        Notes
        -----
        The RMS always falls, because the worst values are gone. It
        does not prove that the section is better. Look at
        ``left_out_``, and compare the two sections: a zone that
        disappears came from a few measurements only.

        A bad electrode spoils several neighbors, which are then
        kept. Remove it with the step ``bad_electrodes`` of
        :class:`~watex.DataProcessor`.

        See Also
        --------
        plot_errors : See the measurements that are far.
        hide_measurements : Test the section in a harder way.

        Examples
        --------
        >>> import watex as wx
        >>> plan = wx.make_survey("wenner", n_electrodes=24)
        >>> ground = wx.Ground2D(wx.Mesh2D.from_survey(plan), 100)
        >>> line = ground.simulate(plan, random_state=0).to_frame()
        >>> line.loc[[20, 50], "resistance"] *= 3
        >>> table = line[["a", "b", "m", "n", "resistance"]]
        >>> clean = wx.ERT().fit(table).trim()
        >>> clean.left_out_.index.tolist()
        [20, 50]
        """
        from ._trim import trim_section

        self._check_fitted()
        return trim_section(self, most, keep_neighbors, rounds)

    @with_docs(SHARED_DOCS)
    @validate_params({"part": FRACTION, "random_state": SEED})
    def hide_measurements(
        self, part: float = 0.1, *, random_state: Any = 0
    ) -> pd.DataFrame:
        """Hide some measurements, and predict them from the others.

        Use it to choose between settings on your own line. A small
        misfit is not a proof, because a section can also follow the
        noise. A section that predicts measurements it has never seen
        is nearer to the ground.

        Parameters
        ----------
        part : float, default=0.1
            Part of the measurements to hide.
        %(random_state)s
            With the same number, all the settings are compared on the
            same measurements.

        Returns
        -------
        DataFrame
            One row for each hidden measurement: ``x`` and ``depth``
            (m), the apparent resistivity ``measured`` and
            ``expected`` (ohm.m), and their ``difference`` (%%).

        Notes
        -----
        The line is inverted once more. The hidden measurements test
        only what the line sees: two sections that differ in the deep
        rock can predict them equally well.

        Examples
        --------
        >>> import watex as wx
        >>> plan = wx.make_survey("wenner", n_electrodes=24)
        >>> mesh = wx.Mesh2D.from_survey(plan)
        >>> rho = mesh.fill(2000)
        >>> rho[mesh.box(depth=(0, 8))] = 60
        >>> ground = wx.Ground2D(mesh, rho)
        >>> ert = wx.ERT().fit(ground.simulate(plan, random_state=0))
        >>> hidden = ert.hide_measurements()
        >>> bool(hidden["difference"].median() < 6)
        True
        """
        from ._hidden import predict_hidden

        self._check_fitted()
        return predict_hidden(self, part, random_state)

    def _views(self, frequency: float | None = None) -> dict:
        """Return what can be drawn, by name."""
        from ._plot import VIEWS

        return VIEWS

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
            ``"conductivity"``, the inverse of the resistivity;
            ``"misfit"``, to find bad measurements; or
            ``"coverage"``. After :meth:`explore`: ``"low"``,
            ``"median"``, ``"high"`` and ``"uncertainty"``. Give
            a list to draw several of them in one figure, such as
            ``["measured", "section"]``. ``"step_2"`` is the section
            after the second iteration. ``"all"`` draws the measured,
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
            self._views(),
            _plot.ALL,
            kind,
            ax,
            levels,
            title,
            stations,
        )

    @validate_params(
        {
            "resistivity": [*POSITIVE, None],
            "from_depth": NOT_NEGATIVE,
            "conductive": YES_NO,
        }
    )
    def find_rock(
        self,
        resistivity: float | None = None,
        *,
        from_depth: float = 0.0,
        conductive: bool = False,
    ) -> pd.DataFrame:
        """Find the top of the rock along the line.

        At each place, it is the depth that parts the ground in two
        the best: most of what is over it is below a resistivity, and
        most of what is under it is above.

        Parameters
        ----------
        resistivity : float, optional
            Between that of the cover and that of the rock (ohm.m). By
            default, it is found from the section: the middle, in
            logarithm, between its low and its high values.
        from_depth : float, default=0
            Look only deeper than this (m), if boulders or a hard
            crust are near the surface.
        conductive : bool, default=False
            True for a layer that conducts better than its cover, such
            as clay or salt water under sand.

        Returns
        -------
        DataFrame
            ``x``, ``depth`` and ``elevation`` of the rock (m). The
            depth is missing where the rock was not reached. After
            :meth:`explore`, ``low`` and ``high`` are the ends of the
            depth in 90 % of the likely sections. The resistivity of
            the limit is in ``attrs["resistivity"]``.

        See Also
        --------
        refine : Invert again with the depths of boreholes.

        Notes
        -----
        Use ``style="sharp"``. The usual style makes every limit
        gradual, and gives a shallow rock too deep.
        """
        from ._rock import find_rock

        self._check_fitted()
        return find_rock(self, resistivity, from_depth, conductive)

    def save_section(
        self,
        path: PathLike,
        *,
        value: str = "resistivity",
        step: float | None = None,
    ) -> Path:
        """Write the section for Surfer, or as a table.

        Parameters
        ----------
        path : str or path-like
            ``.grd`` for a grid of Surfer, whose axes are the distance
            and the elevation, or minus the depth on flat ground. It
            is empty outside of the measurements. ``.xyz``, ``.csv``
            or ``.xlsx`` for a table with one row for each block: its
            place, its resistivity (ohm.m), its conductivity (mS/m)
            and the other columns of ``section_``, with the
            coordinates if the survey has them.
        value : str, default="resistivity"
            Column of ``section_`` of the grid, or ``"conductivity"``.
        step : float, optional
            Between two points of the grid (m). By default, a quarter
            of the electrode spacing.

        Returns
        -------
        Path
            The file.

        Examples
        --------
        >>> ert.save_section("line.grd")  # doctest: +SKIP
        """
        from ._export import save_section

        self._check_fitted()
        return save_section(self, path, value, step)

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

    @with_docs(SHARED_DOCS)
    def plot_blocks(
        self,
        data: ElectricalSurvey | None = None,
        ax: Axes | None = None,
    ) -> Axes:
        """Draw the blocks, with the known zones and the borders.

        Parameters
        ----------
        data : ElectricalSurvey, optional
            A survey, to see the blocks before the inversion. By
            default, those of the inversion that was done.
        %(ax)s

        Returns
        -------
        matplotlib Axes
        """
        if data is None:
            self._check_fitted()
            return draw_blocks(
                ax,
                self.survey_,
                self.mesh_,
                self.blocks_,
                self.settings_,
            )
        settings = SectionSettings.make(self.settings)
        settings = settings.with_known(data)
        return draw_blocks(
            ax, data, *self._cut(data, settings), settings
        )

    @with_docs(SHARED_DOCS)
    def plot_errors(
        self, limit: float | None = None, ax: Axes | None = None
    ) -> Axes:
        """Draw how many measurements have a large difference.

        Parameters
        ----------
        limit : float, optional
            Show in red the measurements above this difference (%%).
        %(ax)s

        Returns
        -------
        matplotlib Axes
        """
        self._check_fitted()
        return draw_errors(self, ax, limit)

    @with_docs(SHARED_DOCS)
    def plot_progress(self, ax: Axes | None = None) -> Axes:
        """Draw the RMS after each iteration.

        Parameters
        ----------
        %(ax)s

        Returns
        -------
        matplotlib Axes
        """
        self._check_fitted()
        return draw_progress(self, ax)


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
    if survey.buried:
        strong = survey.signal >= WEAK
        if not strong.all():
            log.append(
                f"{(~strong).sum()} measurement(s) in the boreholes "
                "were left out: over a uniform ground their voltage "
                "is nearly 0, so the noise decides it."
            )
            survey = survey.select(strong)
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


def _make_mesh(
    survey: ElectricalSurvey,
    depth: float | None,
    settings: SectionSettings,
) -> Mesh2D:
    """Return a mesh with the limits that the settings ask."""
    rows = settings.rows or ()
    if rows and depth is None:
        depth = rows[-1]
    # A block has one cell or more.
    cells = max(
        settings.cells, int(np.ceil(1 / settings.block_width - 1e-9))
    )
    return Mesh2D.from_survey(
        survey,
        cells=cells,
        depth=depth,
        terrain=settings.terrain,
        rows=[*rows, *settings.known_depths],
    )


def _known_blocks(
    blocks: Blocks,
    mesh: Mesh2D,
    settings: SectionSettings,
    log: list[str],
    chosen: int,
) -> tuple[NDArray, NDArray, NDArray]:
    """Return the blocks that are known, their values and errors.

    The person gave the first ``chosen`` zones, and the file the rest.
    """
    place = true_places(blocks, mesh)
    value = np.full(len(place[0]), np.nan)
    error = value.copy()
    for number, zone in enumerate(settings.zones, 1):
        inside = zone.contains(*place)
        if not inside.any() and number > chosen:
            log.append(
                "A known region of the file has no block of the "
                "section, so it was not used. Smaller blocks can "
                "follow it: see `block_width` and `first_row`."
            )
            continue
        if not inside.any():
            raise ValidationError(
                f"The known zone {number} has no block of the "
                "section. It is outside, or smaller than a block."
            )
        value[inside] = np.log(zone.resistivity)
        error[inside] = np.log1p(zone.error)
    held = np.flatnonzero(np.isfinite(value))
    if held.size:
        log.append(
            f"{held.size} blocks are in known zones and stay near "
            "their values. The other blocks follow them."
        )
    return held, value[held], error[held]
