from __future__ import annotations

import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd
from scipy.sparse import csr_array

from ...api.docs import SHARED_DOCS
from ...api.progress import current_tracker
from ...api.registry import Reference, register
from ...api.typing import ArrayLike, NDArray, Stations, SurveyLike
from ...base import BaseSurveyModel
from ...compat.sklearn import (
    COUNT,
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
from ...forward._arrivals import make_rays
from ...inversion import Tuning, invert_smooth
from ...io import read_refraction
from ...mesh import Mesh2D
from ...survey import RefractionSurvey
from ..ert._blocks import make_blocks, true_places
from ..ert._rock import find_rock

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_STYLES = ("smooth", "blocky", "sharp")
# A time is not better than this part of its value: the picks are
# less sure far from the shot.
_PART = 0.02
# A line sees down to about a third of its longest offset.
_DEPTH = 1 / 3
# The mesh is this much deeper, so that no ray follows its end.
_MORE = 1.2
# The smoothing that cross-validation chooses is too strong here: with
# a fifth of it, the rock of simulated grounds is found better.
_LESS = 0.2
# Velocities that a ground can have (m/s).
_SLOW, _FAST = 50.0, 9000.0
_FEW = 10
# The sharp style needs more iterations.
_LONGER = 2
_DOUBT = 0.5
# A block with fewer rays than this is not seen.
_RAYS = 1.0


@register(
    "srt.inversion",
    summary="Velocity section from the first arrivals of a wave",
    status="experimental",
    assumptions=(
        "The ground does not change across the line, and the velocity "
        "increases with depth: a slow layer under a fast one is not "
        "seen. Many sections can explain the same times."
    ),
    reference=Reference(
        authors=("Moser, T. J.",),
        year=1991,
        title="Shortest path calculation of seismic rays",
        journal="Geophysics",
        volume="56",
        pages="59-67",
        doi="10.1190/1.1442958",
    ),
)
@with_docs(SHARED_DOCS)
class SRT(BaseSurveyModel):
    """Find the velocity of the ground under a refraction line.

    Parameters
    ----------
    style : {"smooth", "blocky", "sharp"}, default="smooth"
        ``"smooth"`` for gradual changes, as in a weathered rock.
        ``"blocky"`` and ``"sharp"`` for a clear limit.
    robust : bool, default=True
        Give less weight to the picks that do not fit the others.
    error : float, default=0.5
        Usual error of a pick near the shot (ms). 2 %% of the time is
        added to it. The errors of the file are used where they are
        larger.
    flatness : float, default=1.0
        More than 1 for horizontal layers, less than 1 for vertical
        structures.
    depth : float, optional
        Depth of the section (m). By default, a third of the longest
        distance between a shot and a geophone.
    max_iter : int, default=20
        Largest number of iterations. ``style="sharp"`` does up to two
        times more.
    %(verbose)s

    Attributes
    ----------
    section_ : DataFrame
        One row for each block: ``x``, ``depth`` and ``elevation`` of
        its center (m), ``velocity`` (m/s), ``rays``, the number of
        rays that cross it, and ``seen``, True where there is one.
    misfit_ : float
        RMS difference between the times and those of the section (ms).
        Doubtful picks count less.
    abs_error_ : float
        Mean absolute difference, with all the picks (ms).
    n_data_, n_doubtful_, n_iter_ : int
        Arrivals used, those that count less, and iterations done.
    predicted_ : ndarray
        Times that the section gives (ms).
    weight_ : ndarray
        Weight of each arrival, 1 for a good one.
    survey_ : RefractionSurvey
        The arrivals used.
    mesh_ : Mesh2D
        The mesh of the calculation.
    fit_log_ : list of str
        What WATex decided, and what to check.

    See Also
    --------
    read_refraction : Read the picked times.
    ERT : Resistivity of the same ground.

    Examples
    --------
    >>> import watex as wx
    >>> plan = wx.make_refraction(24, spacing=5)
    >>> mesh = wx.Mesh2D.from_stations(plan.stations, depth=30)
    >>> speed = mesh.fill(500)
    >>> speed[mesh.box(depth=(8, 99))] = 3000
    >>> line = wx.simulate_arrivals(plan, mesh, speed, random_state=0)
    >>> srt = wx.SRT().fit(line)
    >>> bool(srt.misfit_ < 1)
    True
    """

    _kind = "Seismic refraction tomography"
    _reader = staticmethod(read_refraction)
    _results = {
        "misfit": "ms",
        "abs_error": "ms",
        "n_data": "",
        "n_doubtful": "",
        "n_iter": "",
    }

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "style": [StrOptions(_STYLES)],
        "robust": YES_NO,
        "error": POSITIVE,
        "flatness": POSITIVE,
        "depth": [*POSITIVE, None],
        "max_iter": COUNT,
    }

    def __init__(
        self,
        *,
        style: str = "smooth",
        robust: bool = True,
        error: float = 0.5,
        flatness: float = 1.0,
        depth: float | None = None,
        max_iter: int = 20,
        verbose: int | bool | None = None,
    ) -> None:
        self.style = style
        self.robust = robust
        self.error = error
        self.flatness = flatness
        self.depth = depth
        self.max_iter = max_iter
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        data: SurveyLike | RefractionSurvey,
        *,
        topography: SurveyLike | None = None,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> SRT:
        """Find the section.

        Parameters
        ----------
        data : RefractionSurvey, str, path-like or DataFrame
            The arrivals, or a file that
            :func:`~watex.read_refraction` reads.
        topography : str, path-like or DataFrame, optional
            A table with ``x`` and ``elevation`` (m).
        %(columns)s
        %(sheet)s

        Returns
        -------
        SRT
            The fitted object.
        """
        self._name = ""
        if isinstance(data, RefractionSurvey):
            survey = data
            if topography is not None:
                raise ValidationError(
                    "This survey has its own topography. Give it to "
                    "read_refraction instead."
                )
        else:
            survey = read_refraction(
                data,
                topography=topography,
                columns=columns,
                sheet=sheet,
            )
            if isinstance(data, (str, Path)):
                self._name = Path(data).stem
        log = list(survey.log)
        if "time" not in survey.data:
            raise SurveyError(
                "This survey has no times. Add them with "
                "with_data(time=...)."
            )
        if len(survey) < _FEW:
            raise SurveyError(
                f"There are only {len(survey)} arrivals. A section "
                f"needs at least {_FEW}."
            )
        tracker = current_tracker()
        with tracker.stage("mesh and rays"):
            mesh = _make_mesh(survey, self.depth)
            blocks = make_blocks(mesh, survey.spacing, self.flatness)
            rays = make_rays(mesh, survey)
        size = blocks.links.shape[1]
        tracker.info(f"{len(survey)} arrivals, {size} blocks")
        group = csr_array(
            (
                np.ones(mesh.n_cells),
                (np.arange(mesh.n_cells), blocks.cell),
            ),
            shape=(mesh.n_cells, size),
        )
        time = survey.data["time"].to_numpy()
        error = np.hypot(self.error, _PART * time)
        if "error" in survey.data:
            error = np.fmax(error, survey.data["error"])

        def predict(model: NDArray) -> NDArray:
            return 1e3 * rays.times(np.exp(model)[blocks.cell])

        def derive(model: NDArray) -> tuple[NDArray, NDArray]:
            speed = np.exp(model)
            found, way = rays.paths(speed[blocks.cell])
            change = -1e3 * (way @ group).toarray() / speed
            return 1e3 * found, change

        sharp = self.style == "sharp"
        limit = self.max_iter * (_LONGER if sharp else 1)
        found = invert_smooth(
            predict,
            derive,
            time,
            error=error,
            links=blocks.links,
            start=_first_guess(survey, blocks.centers[1]),
            robust=self.robust,
            blocky=self.style == "blocky",
            max_iter=limit,
            tuning=Tuning(
                still=0.01,
                bounds=(np.log(_SLOW), np.log(_FAST)),
                careful=True,
                scale=_LESS,
                sharpness=1.0 if sharp else None,
                apart=blocks.apart if sharp else None,
            ),
        )
        left, weight = found.predicted - time, found.weight
        self.survey_, self.mesh_, self.blocks_ = survey, mesh, blocks
        self.predicted_, self.weight_ = found.predicted, weight
        self.error_ = error
        self.misfit_ = float(
            np.sqrt(np.average(left**2, weights=weight))
        )
        self.abs_error_ = float(np.abs(left).mean())
        self.n_data_ = len(survey)
        self.n_doubtful_ = int((weight < _DOUBT).sum())
        self.n_iter_ = len(found.history)
        x, depth = true_places(blocks, mesh)
        ground = np.interp(x, mesh.x, mesh.elevation)
        crossed = (found.change < 0).sum(axis=0)
        self.section_ = pd.DataFrame(
            {
                "x": x,
                "depth": depth,
                "elevation": ground - depth,
                "velocity": np.exp(found.model),
                "rays": crossed,
                "seen": crossed >= _RAYS,
            }
        )
        self._explain(log)
        if not found.converged:
            warnings.warn(
                f"The section still changed after {limit} "
                "iterations. Increase `max_iter`.",
                ConvergenceWarning,
                stacklevel=2,
            )
        return self._finish(log)

    def _explain(self, log: list[str]) -> None:
        part = self.n_doubtful_ / self.n_data_
        if part > 0.1:
            log.append(
                f"{part:.0%} of the picks do not fit the others. Look "
                "at them with plot('arrivals')."
            )
        late = self.misfit_ / np.median(self.error_)
        if late > 2:
            log.append(
                f"The section leaves {self.misfit_:.1f} ms, more than "
                "the error of the picks. Check the picks, and the "
                "start of the records. If they are less sure, as with "
                "S waves, give a larger `error`."
            )

    def _deepest(self) -> NDArray:
        """Return how deep the rays go in each column."""
        count = len(self.blocks_.x) - 1
        table = self.section_
        depth = table["depth"].to_numpy().reshape(-1, count)
        seen = table["seen"].to_numpy().reshape(-1, count)
        return np.where(seen, depth, 0).max(axis=0)

    def find_rock(
        self,
        velocity: float | None = None,
        *,
        from_depth: float = 0.0,
    ) -> pd.DataFrame:
        """Find the top of the rock along the line.

        At each place, it is the depth that parts the ground in two
        the best: most of what is over it is slower than a velocity,
        and most of what is under it is faster.

        Parameters
        ----------
        velocity : float, optional
            Between that of the cover and that of the rock (m/s). By
            default, the middle, in logarithm, between the low and the
            high values of the section.
        from_depth : float, default=0
            Look only deeper than this (m).

        Returns
        -------
        DataFrame
            ``x``, ``depth`` and ``elevation`` of the rock (m). The
            depth is missing where no ray reached the rock. The
            velocity of the limit is in ``attrs["velocity"]``.
        """
        self._check_fitted()
        return find_rock(
            self,
            velocity,
            from_depth,
            conductive=False,
            name="velocity",
            last=self._deepest(),
        )

    @with_docs(SHARED_DOCS)
    def plot(
        self,
        kind: str = "section",
        ax: Axes | None = None,
        *,
        levels: ArrayLike | None = None,
        title: str | None = None,
        stations: Stations = False,
    ) -> Axes:
        """Draw the section or the arrivals.

        Parameters
        ----------
        kind : {"section", "rays", "arrivals"}, default="section"
            ``"section"`` for the velocity, where there are rays;
            ``"rays"`` for the number of rays in each block; or
            ``"arrivals"`` for the times, with one curve for each
            shot.
        %(ax)s
        %(levels)s
        title : str, optional
            Name of the line. By default, that of the file.
        %(stations)s

        Returns
        -------
        matplotlib Axes
        """
        from ._plot import draw

        self._check_fitted()
        return draw(self, kind, ax, levels, title, stations)


def _make_mesh(
    survey: RefractionSurvey, depth: float | None
) -> Mesh2D:
    """Cut the ground under the line, without margins."""
    places = survey.stations
    if len(places) < 3:
        raise SurveyError("A section needs 3 places or more.")
    if depth is None:
        depth = _DEPTH * float(survey.offset.max())
    low = float(survey.data["shot_depth"].max())
    if low >= depth:
        raise ValidationError(
            f"`depth` must be more than {low:g} m, the depth of the "
            "deepest shot."
        )
    hill = survey.topography
    mesh = Mesh2D.from_stations(
        places,
        depth=depth,
        topography=(hill["x"], hill["elevation"]),
        cells=2,
    )
    inside = (mesh.x >= places[0] - 1e-9) & (
        mesh.x <= places[-1] + 1e-9
    )
    return Mesh2D(
        mesh.x[inside],
        mesh.depth[mesh.depth <= _MORE * depth],
        elevation=mesh.elevation[inside],
    )


def _first_guess(survey: RefractionSurvey, depth: NDArray) -> NDArray:
    """Return a velocity that increases with depth."""
    away = survey.offset
    speed = 1e3 * away / survey.data["time"].to_numpy()
    near = np.median(speed[away <= np.quantile(away, 0.1)])
    far = np.quantile(speed[away >= np.quantile(away, 0.8)], 0.9)
    far = max(1.5 * far, 1.2 * near)
    part = np.clip(depth / (0.6 * _DEPTH * away.max()), 0, 1)
    low, high = np.clip([near, far], 1.1 * _SLOW, 0.9 * _FAST)
    return np.log(low + (high - low) * part)
