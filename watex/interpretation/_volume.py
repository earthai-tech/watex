"""One inversion for all the lines of a site."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import csr_array, diags_array, kron, vstack

from ..api.docs import SHARED_DOCS
from ..api.progress import current_tracker
from ..api.registry import Reference, register
from ..api.typing import ArrayLike, NDArray
from ..base import BaseSurveyModel
from ..compat.sklearn import (
    COUNT,
    FRACTION,
    POSITIVE,
    YES_NO,
    StrOptions,
)
from ..decorators import with_docs
from ..exceptions import (
    ConvergenceWarning,
    SurveyError,
    ValidationError,
)
from ..forward import VolumeSolver
from ..inversion import from_size, invert_large, to_size
from ..io import read_ert
from ..mesh import Mesh3D
from ..processing import DataProcessor
from ..processing._lines import find_electrodes
from ..survey import ElectricalSurvey
from ._block import GroundBlock
from ._build import _pair, _read_places, _round, make_block

if TYPE_CHECKING:
    from mpl_toolkits.mplot3d import Axes3D

# Fewer measurements than this can not make a volume.
_FEW = 50
# More than this repeat each other, and need much memory.
_MANY = 20000
# Electrodes between two lines: more leave the ground unknown there.
_APART = 4
_DOUBT = 0.5
# Usual error of the polarization, as a part of the middle value.
_IP_ERROR = 0.1
# No electrode is between the lines, so a layer must go on from one
# line to the next. Without this, thin layers stop there.
_FLAT = 4.0


@register(
    "ert.volume",
    summary="Resistivity in 3D from parallel or crossing lines",
    status="experimental",
    assumptions=(
        "Lines are not more than about four electrode spacings "
        "apart. Many volumes can explain the same data: this one is "
        "the smoothest. Details fade with depth."
    ),
    reference=Reference(
        authors=("Loke, M. H.", "Barker, R. D."),
        year=1996,
        title=(
            "Practical techniques for 3D resistivity surveys and "
            "data inversion"
        ),
        journal="Geophysical Prospecting",
        volume="44",
        pages="499-523",
        doi="10.1111/j.1365-2478.1996.tb00162.x",
    ),
)
@with_docs(SHARED_DOCS)
class ERT3D(BaseSurveyModel):
    """Find the resistivity of a volume under many lines.

    All the lines are inverted together, with a ground that changes in
    all directions. Use it for lines that are close to each other. For
    a few lines far apart, use :class:`~watex.ERT` on each one, then
    :func:`~watex.make_block`.

    Parameters
    ----------
    style : {"smooth", "blocky"}, default="smooth"
        ``"smooth"`` for gradual changes. ``"blocky"`` for sharp
        limits, such as gravel over rock.
    robust : bool, default=True
        Give less weight to measurements that do not fit the others.
    error : float, default=0.03
        Usual error of the measurements, as a part of their value.
        The errors of the files are used where they are larger.
    flatness : float, default=1.0
        More than 1 for horizontal layers, less than 1 for vertical
        structures.
    depth : float, optional
        Depth of the volume (m). By default, 1.5 times the deepest
        measurement.
    max_iter : int, default=10
        Largest number of iterations.
    %(verbose)s

    Attributes
    ----------
    block_ : GroundBlock
        The volume, to draw, to save, or for
        :class:`~watex.TargetBodies`.
    misfit_ : float
        Usual difference between the data and the volume (%%).
        Doubtful measurements count less.
    abs_error_ : float
        Mean absolute difference (%%), with all the measurements.
    n_data_, n_lines_ : int
        Measurements and lines used.
    n_doubtful_ : int
        Measurements that do not fit the others and count less.
    n_iter_ : int
        Iterations done.
    lines_ : DataFrame
        For each line, its measurements, its misfit (%%) and the part
        of them that is doubtful (%%).
    data_ : DataFrame
        For each measurement, its ``line``, ``x`` and ``depth`` (m),
        and the apparent resistivity ``measured`` and ``calculated``
        (ohm.m), with its ``weight``.
    fit_log_ : list of str
        What WATex decided, and what to check.

    See Also
    --------
    make_block : Join lines that were inverted one by one.
    TargetBodies : Find rock, water or ore in the volume.

    Examples
    --------
    >>> import watex as wx
    >>> plan = wx.make_survey("wenner", n_electrodes=12, spacing=5)
    >>> mesh = wx.Mesh2D.from_survey(plan)
    >>> clay = mesh.box(depth=(5, 100))
    >>> rho = mesh.fill(300)
    >>> rho[clay] = 40
    >>> line = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)
    >>> lines = {
    ...     f"L{i}": (line, [(10 * i, 0), (10 * i, 55)])
    ...     for i in range(4)
    ... }
    >>> model = wx.ERT3D().fit(lines)
    >>> under = model.block_.at(15, 25)["resistivity"]
    >>> bool(under.iloc[0] > 200 and under.iloc[-1] < 100)
    True
    """

    _kind = "Electrical resistivity tomography in 3D"
    _results: ClassVar[dict[str, str]] = {
        "misfit": "%",
        "abs_error": "%",
        "n_lines": "",
        "n_data": "",
        "n_doubtful": "",
        "n_iter": "",
    }

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "style": [StrOptions(("smooth", "blocky"))],
        "robust": YES_NO,
        "error": FRACTION,
        "flatness": POSITIVE,
        "depth": [*POSITIVE, None],
        "max_iter": COUNT,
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
        verbose: int | bool | None = None,
    ) -> None:
        self.style = style
        self.robust = robust
        self.error = error
        self.flatness = flatness
        self.depth = depth
        self.max_iter = max_iter
        self.verbose = verbose

    def fit(
        self,
        lines: Mapping[str, tuple[Any, ArrayLike]],
        *,
        topography: pd.DataFrame | None = None,
        cell: float | None = None,
    ) -> ERT3D:
        """Find the volume.

        Parameters
        ----------
        lines : mapping
            For each name, a survey and its path: ``(survey, path)``.
            The survey is an ElectricalSurvey, or a file that
            :func:`~watex.read_ert` reads. The path has the points
            (easting, northing) from the first electrode to the last
            one, in metres. Two are enough for a straight line.
        topography : DataFrame, optional
            ``easting``, ``northing`` and ``elevation`` of points of
            the ground (m). By default, that of the lines.
        cell : float, optional
            Side of the cells of ``block_`` (m). By default, half of
            the distance between two electrodes, or more on a large
            site.

        Returns
        -------
        ERT3D
            The fitted object.
        """
        log: list[str] = []
        tracks = [
            _Line(str(name), *_pair(name, item), log)
            for name, item in lines.items()
        ]
        if len(tracks) < 2:
            raise SurveyError(
                "A volume needs two lines or more. For one line, use "
                "ERT."
            )
        _find_bad_contacts(tracks, log)
        total = sum(len(t.survey) for t in tracks)
        if total > _MANY:
            for track in tracks:
                track.survey = track.survey.independent()
            few = sum(len(t.survey) for t in tracks)
            log.append(
                f"{few} of the {total} measurements were used. The "
                "others are sums of these."
            )
            total = few
        if total < _FEW:
            raise SurveyError(
                f"{total} usable measurements are not enough for a "
                f"volume. At least {_FEW} are needed."
            )
        self._check_tracks(tracks)
        site = _Site(tracks, self.depth)
        site.check(log)
        tracker = current_tracker()
        with tracker.stage("mesh and solver"):
            solver, factor = site.prepare(topography)
        blocks = _Blocks(solver.mesh, self.flatness)
        data = pd.concat([t.survey.data for t in tracks])
        # The mesh knows the effect of the hills.
        measured = data["resistance"].to_numpy() * factor
        error = np.full(total, float(self.error))
        if "error" in data:
            known = data["error"].fillna(self.error).to_numpy()
            error = np.maximum(known, self.error)
        good = measured > 0
        if not good.all():
            # Steep hills can turn the sign of a weak measurement.
            error = np.where(good, error, 1e3)
            measured = np.where(good, measured, np.median(measured))
        tracker.info(f"{total} measurements, {blocks.count} blocks")

        def derive(model: NDArray) -> tuple[NDArray, NDArray]:
            found, change = solver.sensitivity(
                np.exp(model)[blocks.cell], blocks.cell, blocks.count
            )
            ratio = np.maximum(found / solver.uniform, 1e-12)
            return np.log(ratio), change

        observed = np.log(measured)
        found = invert_large(
            derive,
            observed,
            error=error,
            links=blocks.links,
            start=np.full(blocks.count, np.median(observed)),
            robust=self.robust,
            blocky=self.style == "blocky",
            max_iter=self.max_iter,
        )
        if not found.converged:
            warnings.warn(
                f"The volume still changed after {self.max_iter} "
                "iterations. Increase `max_iter`.",
                ConvergenceWarning,
                stacklevel=2,
            )
        left = found.predicted - observed
        self.misfit_ = float(
            100 * np.sqrt(np.average(left**2, weights=found.weight))
        )
        self.abs_error_ = float(
            100 * np.expm1(np.mean(np.abs(left[good])))
        )
        self.n_data_, self.n_lines_ = total, len(tracks)
        self.n_doubtful_ = int((found.weight < _DOUBT).sum())
        self.n_iter_ = len(found.history)
        self.data_ = _table(tracks, measured, found)
        self.lines_ = _judge(self.data_)
        reads = {"resistivity": blocks.read(found.model)}
        reads |= self._polarize(found.change, tracks, blocks, log)
        self.block_ = site.join(reads, topography, cell, log)
        self._explain(log)
        return self._finish(log)

    def _check_tracks(self, tracks: list[_Line]) -> None:
        """Check what the lines measured."""

    def _polarize(
        self,
        change: NDArray,
        tracks: list[_Line],
        blocks: _Blocks,
        log: list[str],
    ) -> dict[str, Any]:
        """Return functions that read other properties."""
        return {}

    def _explain(self, log: list[str]) -> None:
        bad = self.lines_[self.lines_["doubtful"] > 25]
        for name in bad.index:
            log.append(
                f"{bad['doubtful'][name]:.0f} % of the measurements "
                f"of line {name!r} do not fit the others. Check its "
                "place and its direction."
            )
        if self.abs_error_ > 15:
            log.append(
                "The volume does not explain the data well. Check "
                "the places of the lines and the contacts of the "
                "electrodes."
            )

    def plot(self, *args: Any, **options: Any) -> Axes3D:
        """Draw the volume, as :meth:`watex.GroundBlock.plot` does."""
        self._check_fitted()
        return self.block_.plot(*args, **options)


@register(
    "ip.volume",
    summary="Resistivity and polarization in 3D from many lines",
    status="experimental",
    assumptions=(
        "Lines are not more than about four electrode spacings "
        "apart. The polarization is weak enough to add up along the "
        "current. A strong conductor can hide it."
    ),
    reference=Reference(
        authors=("Oldenburg, D. W.", "Li, Y."),
        year=1994,
        title="Inversion of induced polarization data",
        journal="Geophysics",
        volume="59",
        pages="1327-1341",
        doi="10.1190/1.1443692",
    ),
)
@with_docs(SHARED_DOCS)
class IP3D(ERT3D):
    """Find the resistivity and the polarization of a volume.

    As :class:`~watex.ERT3D`, for lines that also measured a
    chargeability or a phase. The volume of the resistivity comes
    first, then that of the polarization. Give the ``block_`` to
    :class:`~watex.TargetBodies` to find an ore body or clay.

    Parameters
    ----------
    style, robust, error, flatness, depth, max_iter
        As in :class:`~watex.ERT3D`.
    ip_error : float, optional
        Usual error of the chargeability (mV/V) or of the phase
        (mrad). By default, a tenth of the middle value.
    %(verbose)s

    Attributes
    ----------
    block_ : GroundBlock
        The volume, with ``resistivity`` and ``chargeability``, or
        minus the ``phase``.
    ip_ : str
        ``"chargeability"`` or ``"phase"``.
    ip_misfit_ : float
        Usual difference between the measured polarization and that
        of the volume, in mV/V or mrad. Doubtful values count less.
    n_ip_doubtful_ : int
        Polarizations that do not fit the others and count less.
    data_ : DataFrame
        As in :class:`~watex.ERT3D`, with ``ip_measured``,
        ``ip_calculated`` and ``ip_weight``.
    misfit_, abs_error_, n_data_, n_lines_, n_doubtful_, n_iter_
        For the resistivity, as in :class:`~watex.ERT3D`.
    lines_, fit_log_
        As in :class:`~watex.ERT3D`.

    See Also
    --------
    IP : One line.
    TargetBodies : Find ore in the volume.

    Examples
    --------
    >>> import watex as wx
    >>> plan = wx.make_survey(
    ...     "dipole_dipole", n_electrodes=12, spacing=5
    ... )
    >>> mesh = wx.Mesh2D.from_survey(plan)
    >>> ore = mesh.box(depth=(5, 100))
    >>> m = mesh.fill(5)
    >>> m[ore] = 60
    >>> ground = wx.Ground2D(mesh, 300, chargeability=m)
    >>> line = ground.simulate(plan, random_state=0)
    >>> lines = {
    ...     f"L{i}": (line, [(10 * i, 0), (10 * i, 55)])
    ...     for i in range(4)
    ... }
    >>> model = wx.IP3D().fit(lines)
    >>> under = model.block_.at(15, 25)["chargeability"]
    >>> bool(under.iloc[0] < 20 and under.iloc[-1] > 40)
    True
    """

    _kind = "Induced polarization in 3D"
    _results: ClassVar[dict[str, str]] = {
        **ERT3D._results,
        "ip_misfit": "",
        "n_ip_doubtful": "",
    }
    _parameter_constraints: ClassVar[dict[str, Any]] = {
        **ERT3D._parameter_constraints,
        "ip_error": [*POSITIVE, None],
    }

    def __init__(
        self,
        *,
        style: str = "smooth",
        robust: bool = True,
        error: float = 0.03,
        ip_error: float | None = None,
        flatness: float = 1.0,
        depth: float | None = None,
        max_iter: int = 10,
        verbose: int | bool | None = None,
    ) -> None:
        super().__init__(
            style=style,
            robust=robust,
            error=error,
            flatness=flatness,
            depth=depth,
            max_iter=max_iter,
            verbose=verbose,
        )
        self.ip_error = ip_error

    def _check_tracks(self, tracks: list[_Line]) -> None:
        for name in ("chargeability", "phase"):
            without = [
                t.name for t in tracks if name not in t.survey.data
            ]
            if not without:
                self.ip_ = name
                return
            if len(without) < len(tracks):
                raise SurveyError(
                    f"Line {without[0]!r} has no {name}, and others "
                    "do. Leave it out, or use ERT3D for the "
                    "resistivity only."
                )
        raise SurveyError(
            "These lines have no chargeability and no phase. Use "
            "ERT3D for the resistivity only."
        )

    def _polarize(
        self,
        change: NDArray,
        tracks: list[_Line],
        blocks: _Blocks,
        log: list[str],
    ) -> dict[str, Any]:
        measured = np.concatenate(
            [t.survey.data[self.ip_].to_numpy(float) for t in tracks]
        )
        observed = to_size(measured, self.ip_)
        good = np.isfinite(observed)
        if not good.all():
            log.append(
                f"{(~good).sum()} measurement(s) have no {self.ip_}."
            )
        middle = float(np.median(observed[good]))
        if middle <= 0:
            raise SurveyError(
                f"Most {self.ip_} values have the wrong sign for a "
                "polarized ground. Check the sign in the files."
            )
        size = (
            _IP_ERROR * middle
            if self.ip_error is None
            else self.ip_error / 1000
        )

        def derive(model: NDArray) -> tuple[NDArray, NDArray]:
            part = change * np.exp(model).astype(change.dtype)
            return part.sum(axis=1, dtype=float), part

        found = invert_large(
            derive,
            np.where(good, observed, middle),
            error=np.where(good, size, 1e3 * middle),
            links=blocks.links,
            start=np.full(blocks.count, np.log(middle)),
            robust=self.robust,
            blocky=self.style == "blocky",
            max_iter=2 * self.max_iter,
        )
        weight = np.where(good, found.weight, 0)
        calculated = from_size(found.predicted, self.ip_)
        left = np.where(good, calculated - measured, 0)
        self.ip_misfit_ = float(
            np.sqrt(np.average(left**2, weights=weight))
        )
        self.n_ip_doubtful_ = int((weight[good] < _DOUBT).sum())
        self.data_["ip_measured"] = measured
        self.data_["ip_calculated"] = calculated
        self.data_["ip_weight"] = weight
        inside = blocks.read(found.model)
        sign = -1 if self.ip_ == "phase" else 1

        def read(place: NDArray, depth: NDArray) -> NDArray:
            return sign * from_size(inside(place, depth), self.ip_)

        return {self.ip_: read}


def _find_bad_contacts(tracks: list[_Line], log: list[str]) -> None:
    """Name the electrodes to reject before the inversion.

    One of them is enough to move a body, or to turn its slope. A
    volume that fits the data does not show it.
    """
    for track in tracks:
        work = DataProcessor().fit(track.survey).work_
        found = find_electrodes(work)
        if found:
            names = ", ".join(f"{x:g}" for x in found)
            log.append(
                f"Line {track.name!r}: the electrode(s) at {names} m "
                "seem to have a bad contact. This can move a body or "
                "turn its slope. Reject them before the inversion, "
                "with the step 'bad_electrodes' of DataProcessor."
            )


class _Line:
    """The measurements of a line, and its path on the map."""

    def __init__(
        self, name: str, survey: Any, path: Any, log: list[str]
    ) -> None:
        self.name = name
        if hasattr(survey, "survey_"):
            survey = survey.survey_
        if isinstance(survey, (str, Path, pd.DataFrame)):
            survey = read_ert(survey)
        if not isinstance(survey, ElectricalSurvey):
            raise ValidationError(
                f"Line {name!r} needs a survey or a file. Got "
                f"{type(survey).__name__}."
            )
        if "resistivity" not in survey.data:
            raise SurveyError(f"Line {name!r} has no measurements.")
        if survey.buried or survey.beside:
            where = "in boreholes" if survey.buried else "beside it"
            raise SurveyError(
                f"Line {name!r} has electrodes {where}, which "
                "ERT3D does not calculate. Invert each line with ERT, "
                "and join them with make_block."
            )
        if survey.water is not None:
            raise SurveyError(
                f"Line {name!r} has electrodes under water, which "
                "ERT3D does not calculate. Invert each line with ERT, "
                "and join them with make_block."
            )
        good = (survey.data["resistivity"] > 0).to_numpy()
        if not good.all():
            log.append(
                f"{(~good).sum()} measurement(s) of line {name!r} "
                "with a negative or zero resistivity were left out."
            )
            survey = survey.select(good)
        self.survey = survey
        self.path = _read_places(name, path)
        parts = np.linalg.norm(np.diff(self.path, axis=0), axis=1)
        if len(self.path) < 2 or not parts.sum():
            raise ValidationError(
                f"Line {name!r} needs the places of both ends."
            )
        x = survey.electrodes["x"].to_numpy()
        along = np.append(0, np.cumsum(parts))
        # The map and the tape can differ a little. make_block says
        # when the difference is large.
        along *= np.ptp(x) / along[-1]
        self.place = np.column_stack(
            [
                np.interp(x - x[0], along, self.path[:, i])
                for i in (0, 1)
            ]
        )
        self.unit = float(np.median(np.diff(x)))


class _Site:
    """All the lines, in a frame that follows the longest one."""

    def __init__(
        self, lines: list[_Line], depth: float | None
    ) -> None:
        self.lines = lines
        ends = [t.path[-1] - t.path[0] for t in lines]
        way = max(ends, key=np.linalg.norm)
        way = way / np.linalg.norm(way)
        self.turn = np.array([way, [-way[1], way[0]]])
        self.origin = lines[0].path[0]
        self.unit = float(np.median([t.unit for t in lines]))
        self.place = self.move(np.vstack([t.place for t in lines]))
        self.group = np.repeat(
            range(len(lines)), [len(t.place) for t in lines]
        )
        turned = [self.turn @ (e / np.linalg.norm(e)) for e in ends]
        self.parallel = all(abs(t[1]) < 0.1 for t in turned)
        if depth is None:
            depth = 1.5 * max(
                t.survey.pseudo_position()["depth"].max()
                for t in lines
            )
        self.depth = depth
        first = np.cumsum([0, *(len(t.place) for t in lines)])
        rows = []
        for start, line in zip(first, lines, strict=False):
            some = line.survey.data[list("abmn")].to_numpy()
            rows.append(np.where(some < 0, -1, some + start))
        self.abmn = np.vstack(rows)

    def move(self, place: NDArray) -> NDArray:
        """Return distances along and across, from a map."""
        return (place - self.origin) @ self.turn.T

    def check(self, log: list[str]) -> None:
        """Say when the lines are too far from each other."""
        if not self.parallel:
            return
        middle = np.sort(
            [
                self.place[self.group == i, 1].mean()
                for i in range(len(self.lines))
            ]
        )
        gap = float(np.diff(middle).max())
        if gap > 1.01 * _APART * self.unit:
            log.append(
                f"Two lines are {gap:.0f} m apart, which is "
                f"{gap / self.unit:.0f} times the distance between "
                "electrodes. More than "
                f"{_APART} leaves the ground between them unknown."
            )

    def prepare(
        self, topography: pd.DataFrame | None
    ) -> tuple[VolumeSolver, NDArray]:
        """Return the solver and the geometric factors."""
        # The potential changes less across the lines.
        across = 1.0 if self.parallel else 0.5
        mesh = Mesh3D.from_places(
            self.place,
            (self.unit / 2, across * self.unit),
            self.depth,
        )
        arguments = self.place, self.group, self.abmn
        solver = VolumeSolver(mesh, *arguments)
        factor = _flat_factor(self.place, self.abmn)
        ground = self.ground(topography)
        if ground is None:
            return solver, factor
        u, v = np.meshgrid(mesh.along, mesh.across, indexing="ij")
        # Outside of the lines, the ground stays as at their limit.
        low, high = self.place.min(axis=0), self.place.max(axis=0)
        where = np.clip(
            np.column_stack([u.ravel(), v.ravel()]), low, high
        )
        hills = VolumeSolver(
            mesh.with_elevation(ground(where)), *arguments
        )
        # The small error of the mesh is the same in both.
        return hills, factor * solver.uniform / hills.uniform

    def ground(self, topography: pd.DataFrame | None) -> Any:
        """Return the elevation in the frame of the site."""
        from ._build import _find_ground

        tracks = {}
        for line in self.lines:
            x = line.survey.electrodes["x"].to_numpy()
            tracks[line.name] = SimpleNamespace(
                model=SimpleNamespace(survey_=line.survey),
                start=x[0],
                end=x[-1],
                locate=lambda at, x=x, line=line: np.column_stack(
                    [np.interp(at, x, p) for p in line.place.T]
                ),
            )
        found = _find_ground(tracks, topography)
        every = found(np.vstack([t.place for t in self.lines]))
        if np.ptp(every) == 0:
            return None
        return lambda place: found(place @ self.turn + self.origin)

    def join(
        self,
        reads: dict[str, Any],
        topography: pd.DataFrame | None,
        cell: float | None,
        log: list[str],
    ) -> GroundBlock:
        """Return the volume in cells that follow the map."""
        cut = {}
        deep = max(
            t.survey.pseudo_position()["depth"].max()
            for t in self.lines
        )
        depth = np.linspace(0, deep, 41)
        for line in self.lines:
            x = line.survey.electrodes["x"].to_numpy()
            at = self.move(line.place)
            down, along = np.meshgrid(depth, x, indexing="ij")
            table = pd.DataFrame(
                {
                    "x": along.ravel(),
                    "depth": down.ravel(),
                }
                | {
                    # A section holds the phase itself, negative.
                    name: (-1 if name == "phase" else 1)
                    * read(at, depth).ravel()
                    for name, read in reads.items()
                }
            )
            cut[line.name] = (
                SimpleNamespace(section_=table, survey_=line.survey),
                line.path,
            )
        if cell is None:
            size = np.ptp(self.place, axis=0)
            cell = max(self.unit / 2, _round(size.max() / 60))
        block = make_block(cut, topography=topography, cell=cell)
        place = np.stack(
            np.meshgrid(block.easting, block.northing), axis=-1
        ).reshape(-1, 2)
        known = np.isfinite(block.values["resistivity"])
        for name, read in reads.items():
            values = read(self.move(place), block.depth)
            block.values[name] = np.where(
                known, values.reshape(block.shape), np.nan
            )
        block.reach = _APART * self.unit
        log.extend(block.log)
        block.log = list(log)
        return block


class _Blocks:
    """Groups of cells that have the same resistivity."""

    def __init__(self, mesh: Mesh3D, flatness: float) -> None:
        limits = []
        axes = mesh.along, mesh.across, mesh.depth
        wide = [
            np.median(np.diff(a[s.start : s.stop + 1]))
            for a, s in zip(axes[:2], mesh.inside[:2], strict=True)
        ]
        for axis, some, size in zip(
            axes,
            mesh.inside,
            (2 * wide[0], 2 * wide[0], 0),
            strict=True,
        ):
            limits.append(
                _join(axis[some.start : some.stop + 1], size)
            )
        # The two first layers are thinner than what the data see.
        limits[2] = np.delete(limits[2], 1)
        self.shape = tuple(len(v) - 1 for v in limits)
        self.count = int(np.prod(self.shape))
        self.middle = [(v[1:] + v[:-1]) / 2 for v in limits]
        # The cells around belong to the nearest block.
        place = [
            np.searchsorted(v[1:-1], c)
            for v, c in zip(limits, mesh.centers.T, strict=True)
        ]
        self.cell = np.ravel_multi_index(place, self.shape)
        self.links = _links(limits, flatness)

    def read(self, model: NDArray) -> Any:
        """Return a function that reads the volume."""
        field = RegularGridInterpolator(
            self.middle, model.reshape(self.shape)
        )

        def read(place: NDArray, depth: NDArray) -> NDArray:
            """Return resistivities, one row for each depth."""
            some = np.empty((len(depth), len(place), 3))
            some[..., :2], some[..., 2] = place, depth[:, None]
            low, high = zip(
                *((v[0], v[-1]) for v in self.middle), strict=True
            )
            return np.exp(field(np.clip(some, low, high)))

        return read


def _join(limits: NDArray, size: float) -> NDArray:
    """Keep the limits that are at least ``size`` apart."""
    out = [limits[0]]
    for limit in limits[1:]:
        if limit - out[-1] >= 0.99 * size:
            out.append(limit)
    out[-1] = limits[-1]
    return np.array(out)


def _links(limits: list[NDArray], flatness: float) -> csr_array:
    """Return the differences, whose squares add up to a slope."""
    sizes = [np.diff(v) for v in limits]
    out = []
    for axis in range(3):
        parts = []
        for i, size in enumerate(sizes):
            if i != axis:
                parts.append(diags_array(np.sqrt(size)))
                continue
            apart = 1 / np.sqrt((size[1:] + size[:-1]) / 2)
            parts.append(
                diags_array(
                    [-apart, apart],
                    offsets=[0, 1],
                    shape=(len(apart), len(size)),
                )
            )
        some = kron(kron(parts[0], parts[1]), parts[2])
        out.append(some * (1.0 if axis == 2 else _FLAT * flatness))
    return csr_array(vstack(out))


def _flat_factor(place: NDArray, abmn: NDArray) -> NDArray:
    """Return the geometric factors on a flat ground."""
    total = np.zeros(len(abmn))
    for one, two, sign in (
        (0, 2, 1),
        (0, 3, -1),
        (1, 2, -1),
        (1, 3, 1),
    ):
        near = (abmn[:, one] >= 0) & (abmn[:, two] >= 0)
        gap = place[abmn[near, one]] - place[abmn[near, two]]
        total[near] += sign / np.linalg.norm(gap, axis=1)
    return 2 * np.pi / total


def _table(
    lines: list[_Line], measured: NDArray, found: Any
) -> pd.DataFrame:
    where = pd.concat([t.survey.pseudo_position() for t in lines])
    return pd.DataFrame(
        {
            "line": np.repeat(
                [t.name for t in lines], [len(t.survey) for t in lines]
            ),
            "x": where["x"].to_numpy(),
            "depth": where["depth"].to_numpy(),
            "measured": measured,
            "calculated": np.exp(found.predicted),
            "weight": found.weight,
        }
    )


def _judge(data: pd.DataFrame) -> pd.DataFrame:
    """Return how well the volume explains each line."""
    left = np.log(data["calculated"] / data["measured"])
    some = pd.DataFrame(
        {
            "line": data["line"],
            "weight": data["weight"],
            "part": data["weight"] * left**2,
            "doubtful": 100.0 * (data["weight"] < _DOUBT),
        }
    ).groupby("line", sort=False)
    total = some[["weight", "part"]].sum()
    return pd.DataFrame(
        {
            "n_data": some.size(),
            "misfit": 100 * np.sqrt(total["part"] / total["weight"]),
            "doubtful": some["doubtful"].mean(),
        }
    )
