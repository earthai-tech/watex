"""One inversion for all the electrodes of a site."""

from __future__ import annotations

import os
import warnings
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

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
from ..forward import SiteGrid
from ..inversion import (
    Hold,
    SmoothInversion,
    describe_large,
    from_size,
    invert_large,
    to_size,
)
from ..io import read_ert, read_ert3d
from ..io._objects import is_other
from ..processing import DataProcessor
from ..processing._lines import find_electrodes
from ..survey import ElectricalSurvey, SiteSurvey
from ._block import GroundBlock
from ._build import _pair, _read_places
from ._volume_parts import (
    APART,
    DOUBT,
    Blocks,
    add_trust,
    describe_mesh,
    find_layers,
    join_block,
    judge,
    judge_electrodes,
    make_table,
)
from ._volume_settings import VolumeSettings

if TYPE_CHECKING:
    from mpl_toolkits.mplot3d import Axes3D

# Fewer measurements than this can not make a volume.
_FEW = 50
# More than this repeat each other, and need much memory.
_MANY = 20000
# How strongly a volume stays near its first guess, to see where the
# data do not decide.
_STAY = 0.1
# Usual error of the polarization, as a part of the middle value.
_IP_ERROR = 0.1
# The voltages of the electrodes nearly cancel where moving them by a
# hundredth of the spacing changes the value by more than this part.
# Its apparent resistivity can be negative.
_WEAK = 0.1
# Values below this part of the middle one are not taken as logarithms.
_NEAR_ZERO = 0.1
# Part of the memory of the computer that the derivatives can take.
_MEMORY = 0.35


@register(
    "ert.volume",
    summary="Resistivity in 3D from lines, grids or boreholes",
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
    """Find the resistivity of a volume under a site.

    All the measurements are inverted together, with a ground that
    changes in all directions. The electrodes can be on lines, on a
    grid, anywhere on the map, in boreholes, under water or in a tank.
    For a few lines far apart, use :class:`~watex.ERT` on each one,
    then :func:`~watex.make_block`.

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
        Depth of the volume (m). By default, it is calculated down to
        1.5 times the deepest measurement, and ``block_`` ends at the
        deepest one.
    max_iter : int, default=10
        Largest number of iterations.
    settings : VolumeSettings or dict, optional
        Finer settings: known zones, limits, layers.
    %(verbose)s

    Attributes
    ----------
    block_ : GroundBlock
        The volume, to draw, to save, or for
        :class:`~watex.TargetBodies`. Its ``sensitivity``,
        ``resolution`` and ``voi`` tell where it can be trusted.
    survey_ : SiteSurvey
        The measurements used, with the places of all the electrodes.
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
    electrodes_ : DataFrame
        For each electrode, its place, its measurements and the part
        of them that is doubtful (%%).
    data_ : DataFrame
        For each measurement, its ``line``, its place and ``depth``
        (m), ``x`` along the line, and the apparent resistivity
        ``measured`` and ``calculated``
        (ohm.m), with its ``weight``.
    fit_log_ : list of str
        What WATex decided, and what to check.

    See Also
    --------
    read_ert3d : Read the file of a site.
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

    A grid of electrodes, measured in all directions:

    >>> plan = wx.make_site_survey(rows=5, columns=8, spacing=5)
    >>> clay = wx.KnownVolume(20, easting=(10, 25), depth=(2, 9))
    >>> ground = wx.Ground3D(300, zones=[clay])
    >>> site = ground.simulate(plan, random_state=0)
    >>> model = wx.ERT3D().fit(site)
    >>> bool(model.block_.at(17, 10)["resistivity"].min() < 60)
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
        "settings": [VolumeSettings, dict, None],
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
        settings: VolumeSettings | Mapping[str, Any] | None = None,
        verbose: int | bool | None = None,
    ) -> None:
        self.style = style
        self.robust = robust
        self.error = error
        self.flatness = flatness
        self.depth = depth
        self.max_iter = max_iter
        self.settings = settings
        self.verbose = verbose

    def fit(
        self,
        lines: SiteSurvey | Mapping[str, tuple[Any, ArrayLike]],
        *,
        topography: pd.DataFrame | None = None,
        cell: float | None = None,
    ) -> ERT3D:
        """Find the volume.

        Parameters
        ----------
        lines : SiteSurvey or mapping
            A :class:`~watex.SiteSurvey`, such as
            :func:`~watex.read_ert3d` gives. Or for each line, its
            name with a survey and its path: ``(survey, path)``. This
            survey is an ElectricalSurvey, or a file that
            :func:`~watex.read_ert` reads. The path has the points
            (easting, northing) from the first electrode to the last
            one, in metres. Two are enough for a straight line.
        topography : DataFrame, optional
            ``easting``, ``northing`` and ``elevation`` of points of
            the ground (m). By default, that of the survey.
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
        settings = VolumeSettings.make(self.settings)
        survey = self._read_site(lines, settings, log)
        if topography is not None:
            survey = survey.with_topography(topography)
        settings = settings.with_known(survey.known)
        self._check_survey(survey)
        self.survey_ = survey
        tracker = current_tracker()
        with tracker.stage("mesh and solver"):
            grid, blocks = self._prepare(survey, settings, log)
        _check_gaps(grid, log)
        measured = survey.data["resistance"].to_numpy() * grid.factor
        tracker.info(
            f"{len(survey)} measurements, {blocks.count} blocks, "
            f"{describe_mesh(grid.mesh)}"
        )
        self._grid, self._blocks = grid, blocks
        self._data = _Data(
            measured, *self._find_errors(survey), survey, settings
        )
        bad = int((~self._data.good).sum())
        if bad:
            log.append(
                f"{bad} measurement(s) with a negative apparent "
                "resistivity were left out."
            )
        hold = _hold(settings, blocks)
        found = self._search(self._find_start(settings, blocks), hold)
        if not found.converged:
            warnings.warn(
                f"The volume still changed after {self.max_iter} "
                "iterations. Increase `max_iter`.",
                ConvergenceWarning,
                stacklevel=2,
            )
        data = self._data
        found = replace(found, weight=found.weight * data.good)
        calculated = data.back(found.predicted)
        left = found.predicted - data.observed
        self.misfit_ = float(
            100 * np.sqrt(np.average(left**2, weights=found.weight))
        )
        self.abs_error_ = float(
            100 * np.expm1(np.mean(np.abs(left[data.good])))
        )
        self.n_data_ = len(survey)
        self.data_ = make_table(
            survey, grid, measured, calculated, found.weight
        )
        self.lines_ = judge(self.data_)
        self.electrodes_ = judge_electrodes(survey, self.data_)
        self.n_lines_ = (
            survey.electrodes["line"].nunique()
            if "line" in survey.electrodes
            else 0
        )
        self.n_doubtful_ = int((found.weight < DOUBT)[data.good].sum())
        self.n_iter_ = len(found.history)
        self._model = found.model
        reads = {"resistivity": blocks.read(found.model)}
        reads |= self._polarize(found.change, survey, blocks, log)
        self.block_ = join_block(grid, reads, cell, log, self.depth)
        if settings.trust:
            self._add_trust(found, hold)
        self._explain(log)
        return self._finish(log)

    def _read_site(
        self, lines: Any, settings: VolumeSettings, log: list[str]
    ) -> SiteSurvey:
        """Return the measurements of the site, ready to use."""
        if hasattr(lines, "survey_"):
            lines = lines.survey_
        table = isinstance(lines, (str, Path, pd.DataFrame))
        if table or is_other(lines):
            lines = read_ert3d(lines)
        if isinstance(lines, SiteSurvey):
            survey = lines
            if "resistance" not in survey.data:
                raise SurveyError("This site has no measurements.")
            log.extend(survey.log)
        elif isinstance(lines, Mapping):
            tracks = [
                _Line(str(name), *_pair(name, item), settings, log)
                for name, item in lines.items()
            ]
            if len(tracks) < 2:
                raise SurveyError(
                    "A volume needs two lines or more. For one line, "
                    "use ERT."
                )
            _find_bad_contacts(tracks, log)
            _thin(tracks, log)
            self._check_tracks(tracks)
            survey = SiteSurvey.from_lines(
                {t.name: (t.survey, t.path) for t in tracks}
            )
        else:
            raise ValidationError(
                "ERT3D needs a SiteSurvey, or a mapping of lines. Got "
                f"{type(lines).__name__}."
            )
        if len(survey) < _FEW:
            raise SurveyError(
                f"{len(survey)} usable measurements are not enough "
                f"for a volume. At least {_FEW} are needed."
            )
        return survey

    def _check_tracks(self, tracks: list[_Line]) -> None:
        """Check what the lines measured."""

    def _prepare(
        self,
        survey: SiteSurvey,
        settings: VolumeSettings,
        log: list[str],
    ) -> tuple[SiteGrid, Blocks]:
        """Return the cells and the blocks."""
        options = {
            "depth": self.depth,
            "cells": settings.cells,
            "part_size": settings.part_size,
        }
        layers = settings.layers
        if layers is None and (
            settings.first_layer or settings.layer_growth
        ):
            unit = survey.spacing
            deep = self.depth
            if deep is None:
                where = survey.pseudo_position()["depth"]
                deep = 1.5 * float(where.max())
            layers = find_layers(settings, unit, deep)
        grid = SiteGrid(
            survey, **options, levels=settings.levels, layers=layers
        )
        if grid.parts > 1:
            log.append(
                "The site is large: it was calculated in "
                f"{grid.parts} parts, and inverted as one."
            )
        room = _MEMORY * _find_memory()
        while True:
            blocks = Blocks(grid, settings, self.flatness, layers)
            need = 4.0 * len(survey) * blocks.count
            if need <= room:
                return grid, blocks
            wider = 1.25 * np.sqrt(need / room)
            settings = settings.change(
                block_width=settings.block_width * wider
            )
            log.append(
                "The site is large for the memory of this computer. "
                f"The blocks are {settings.block_width:.2g} spacings "
                "wide."
            )

    def _find_errors(
        self, survey: SiteSurvey
    ) -> tuple[NDArray, NDArray]:
        """Return the errors of the values, and of the places."""
        error = np.full(len(survey), float(self.error))
        if "error" in survey.data:
            known = survey.data["error"].fillna(self.error)
            error = np.maximum(known.to_numpy(), self.error)
        shift = self._blocks.settings.place_error
        if shift == 0 or (shift is None and self._grid.lines):
            return error, np.zeros(len(survey))
        # A small mistake of the places counts where the voltages
        # nearly cancel.
        place = survey.position_error(shift)
        return error, np.where(np.isfinite(place), place, 1e3)

    def _find_start(
        self, settings: VolumeSettings, blocks: Blocks
    ) -> NDArray:
        """Return the first volume."""
        start = settings.start
        data = self._data
        middle = float(np.median(np.log(data.ratio[data.ratio > 0])))
        if start is None:
            out = np.full(blocks.count, middle)
        elif isinstance(start, GroundBlock):
            frame = start.to_frame()
            names = ["easting", "northing", "depth"]
            near = cKDTree(frame[names]).query(blocks.centers)[1]
            out = np.log(frame["resistivity"].to_numpy()[near])
        else:
            out = np.full(blocks.count, np.log(float(start)))
        known = blocks.hold("resistivity")
        if known is not None:
            inside = np.isfinite(known[1])
            out[inside] = np.log(known[0][inside])
        return out

    def _search(
        self, start: NDArray, hold: Hold | None = None
    ) -> SmoothInversion:
        """Find the volume from a first one."""
        blocks, data = self._blocks, self._data
        solver = self._grid.solver

        def derive(model: NDArray) -> tuple[NDArray, NDArray]:
            found, change = solver.sensitivity(
                np.exp(model)[blocks.cell], blocks.cell, blocks.count
            )
            return data.compare(found / solver.uniform, change)

        return invert_large(
            derive,
            data.observed,
            error=data.error,
            links=blocks.links,
            start=start,
            robust=self.robust,
            blocky=self.style == "blocky",
            max_iter=self.max_iter,
            hold=hold,
        )

    def _add_trust(
        self, found: SmoothInversion, hold: Hold | None
    ) -> None:
        """Find how well each part of the volume is known."""
        blocks, error = self._blocks, self._data.error
        part = np.sqrt(found.weight) / error
        seen = np.zeros(blocks.count)
        for i in range(0, len(part), 2000):
            rows = slice(i, i + 2000)
            some = np.abs(found.change[rows]) * part[rows, None]
            seen += some.sum(axis=0)
        # For the same volume, whatever the size of the blocks.
        size = np.bincount(
            blocks.cell, _sizes(self._grid.mesh), blocks.count
        )
        seen = seen / size
        seen = seen / np.percentile(seen, 95)
        group = blocks.group()
        spread, resolution, _ = describe_large(
            found,
            error,
            blocks.links,
            group,
            blocky=self.style == "blocky",
            hold=hold,
        )
        block = self.block_
        add_trust(block, blocks, "sensitivity", seen)
        add_trust(block, blocks, "resolution", resolution[group])
        if not self._grid.lines:
            block.error["resistivity"] = add_trust(
                block, blocks, "_spread", spread[group]
            )

    def find_reach(self, factor: float = 5.0) -> GroundBlock:
        """Find how deep the measurements decide the volume.

        The inversion is done two more times, from a first volume that
        is more and less resistive, and that stays there where the data
        say nothing. Where the two results differ, the volume comes
        from the first guess. This is the index of the volume of
        investigation of Oldenburg and Li (1999).

        Parameters
        ----------
        factor : float, default=5.0
            The first volumes are this many times more and less
            resistive than the middle of the data.

        Returns
        -------
        GroundBlock
            ``block_``, with the index in ``voi``: near 0 where the
            data decide, near 1 where the first guess does. A usual
            limit is 0.2. :meth:`~watex.GroundBlock.trusted` uses it.
        """
        self._check_fitted()
        if not factor > 1:
            raise ValidationError("`factor` must be more than 1.")
        settings = VolumeSettings.make(self.settings)
        settings = settings.with_known(self.survey_.known)
        middle = self._find_start(
            settings.change(start=None), self._blocks
        )
        hold = _hold(settings, self._blocks) or Hold()
        hold = replace(hold, stay=max(hold.stay, _STAY))
        step = np.log(factor)
        high, low = (
            self._search(middle + way * step, hold).model
            for way in (1, -1)
        )
        index = np.clip(np.abs(high - low) / (2 * step), 0, 1)
        add_trust(self.block_, self._blocks, "voi", index)
        return self.block_

    def _check_survey(self, survey: SiteSurvey) -> None:
        """Check what the site measured."""

    def _polarize(
        self,
        change: NDArray,
        survey: SiteSurvey,
        blocks: Blocks,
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
        some = self.electrodes_
        bad = some[(some["doubtful"] > 50) & (some["n_data"] >= 5)]
        if 0 < len(bad) <= max(3, 0.2 * len(some)):
            names = ", ".join(
                f"{i} ({row.easting:g}, {row.northing:g})"
                for i, row in bad.iterrows()
            )
            log.append(
                "Most measurements of these electrodes do not fit the "
                f"others: {names}. Check their contact and place."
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

    As :class:`~watex.ERT3D`, for a site that also measured a
    chargeability or a phase. The volume of the resistivity comes
    first, then that of the polarization. Give the ``block_`` to
    :class:`~watex.TargetBodies` to find an ore body or clay.

    Parameters
    ----------
    style, robust, error, flatness, depth, max_iter, settings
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
        settings: VolumeSettings | Mapping[str, Any] | None = None,
        verbose: int | bool | None = None,
    ) -> None:
        super().__init__(
            style=style,
            robust=robust,
            error=error,
            flatness=flatness,
            depth=depth,
            max_iter=max_iter,
            settings=settings,
            verbose=verbose,
        )
        self.ip_error = ip_error

    def _check_tracks(self, tracks: list[_Line]) -> None:
        for name in ("chargeability", "phase"):
            without = [
                t.name for t in tracks if name not in t.survey.data
            ]
            if 0 < len(without) < len(tracks):
                raise SurveyError(
                    f"Line {without[0]!r} has no {name}, and others "
                    "do. Leave it out, or use ERT3D for the "
                    "resistivity only."
                )

    def _check_survey(self, survey: SiteSurvey) -> None:
        for name in ("chargeability", "phase"):
            if name in survey.data:
                self.ip_ = name
                return
        raise SurveyError(
            "These lines have no chargeability and no phase. Use "
            "ERT3D for the resistivity only."
        )

    def _polarize(
        self,
        change: NDArray,
        survey: SiteSurvey,
        blocks: Blocks,
        log: list[str],
    ) -> dict[str, Any]:
        settings = blocks.settings
        measured = survey.data[self.ip_].to_numpy(float)
        # Where the voltages nearly cancel, both sides count less.
        part = self._data.slope(self.data_["calculated"].to_numpy())
        observed = to_size(measured, self.ip_) * part
        good = np.isfinite(observed) & self._data.good
        missing = int((~np.isfinite(observed)).sum())
        if missing:
            log.append(f"{missing} measurement(s) have no {self.ip_}.")
        middle = float(np.median(observed[good & (part > 0.5)]))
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

        style = settings.ip_style or self.style
        found = invert_large(
            derive,
            np.where(good, observed, middle),
            error=np.where(good, size, 1e3 * middle),
            links=blocks.links,
            start=np.full(blocks.count, np.log(middle)),
            robust=self.robust,
            blocky=style == "blocky",
            max_iter=2 * self.max_iter,
            hold=_hold_ip(settings, blocks, self.ip_),
        )
        weight = np.where(good, found.weight, 0)
        part = np.where(np.abs(part) > 1e-3, part, 1e-3)
        calculated = from_size(found.predicted / part, self.ip_)
        left = np.where(good, (calculated - measured) * part, 0)
        self.ip_misfit_ = float(
            np.sqrt(np.average(left**2, weights=weight))
        )
        self.n_ip_doubtful_ = int((weight[good] < DOUBT).sum())
        self.data_["ip_measured"] = measured
        self.data_["ip_calculated"] = calculated
        self.data_["ip_weight"] = weight
        self._ip_model = found.model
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
        if track.survey.buried:
            # Its measurements have no neighbours to compare with.
            continue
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
        self,
        name: str,
        survey: Any,
        path: Any,
        settings: VolumeSettings,
        log: list[str],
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
        good = (survey.data["resistivity"] > 0).to_numpy()
        if not good.all() and not settings.negative:
            log.append(
                f"{(~good).sum()} measurement(s) of line {name!r} "
                "with a negative or zero resistivity were left out."
            )
            survey = survey.select(good)
        for zone in ("zones", "borders"):
            if getattr(survey, "known", {}).get(zone):
                log.append(
                    f"The known zones of line {name!r} are for a "
                    "section, and were not used. Give them to "
                    "VolumeSettings."
                )
                break
        self.survey = survey
        self.path = _read_places(name, path)
        parts = np.linalg.norm(np.diff(self.path, axis=0), axis=1)
        if len(self.path) < 2 or not parts.sum():
            raise ValidationError(
                f"Line {name!r} needs the places of both ends."
            )


def _thin(tracks: list[_Line], log: list[str]) -> None:
    """Leave out the sums of other measurements, if there are many."""
    total = sum(len(t.survey) for t in tracks)
    if total <= _MANY:
        return
    for track in tracks:
        track.survey = track.survey.independent()
    few = sum(len(t.survey) for t in tracks)
    log.append(
        f"{few} of the {total} measurements were used. The others are "
        "sums of these."
    )


def _check_gaps(grid: SiteGrid, log: list[str]) -> None:
    """Say when the lines are too far from each other."""
    if not grid.parallel or len(grid.lines) < 2:
        return
    middle = np.sort([grid.place[r, 1].mean() for r in grid.lines])
    gap = float(np.diff(middle).max())
    if gap > 1.01 * APART * grid.unit:
        log.append(
            f"Two lines are {gap:.0f} m apart, which is "
            f"{gap / grid.unit:.0f} times the distance between "
            "electrodes. More than "
            f"{APART} leaves the ground between them unknown."
        )


def _sizes(mesh: Any) -> NDArray:
    """Return the volume of the cells of the ground (m3)."""
    u, v, w = (
        np.diff(a) for a in (mesh.along, mesh.across, mesh.depth)
    )
    return (u[:, None, None] * v[:, None] * w).ravel()


def _find_memory() -> float:
    """Return the memory of the computer (bytes)."""
    try:
        return float(
            os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        )
    except (AttributeError, ValueError, OSError):
        # Windows does not tell it so easily.
        return 8e9


def _hold(settings: VolumeSettings, blocks: Blocks) -> Hold:
    """Return what is known of the resistivity."""
    known = blocks.hold("resistivity")
    return Hold(
        value=None if known is None else _log(known[0]),
        error=None if known is None else known[1],
        stay=settings.stay,
        bounds=None
        if settings.bounds is None
        else tuple(np.log(settings.bounds)),
        scale=settings.smoothing,
        enough=None
        if settings.enough is None
        else settings.enough / 100,
    )


def _hold_ip(
    settings: VolumeSettings, blocks: Blocks, name: str
) -> Hold:
    """Return what is known of the polarization."""

    def size(value: Any) -> NDArray:
        sign = -1 if name == "phase" else 1
        return _log(to_size(sign * np.asarray(value, float), name))

    known = blocks.hold("polarization")
    return Hold(
        value=None if known is None else size(known[0]),
        error=None if known is None else known[1],
        bounds=None
        if settings.ip_bounds is None
        else tuple(size(settings.ip_bounds)),
        scale=settings.ip_smoothing,
    )


def _log(values: NDArray) -> NDArray:
    return np.log(np.where(values > 0, values, 1.0))


class _Data:
    """The measurements, as the inversion compares them.

    They are logarithms, but a value near 0 or negative has none. An
    inverse hyperbolic sine takes its place: it is the same for large
    values, and goes through 0.
    """

    def __init__(
        self,
        ratio: NDArray,
        error: NDArray,
        place: NDArray,
        survey: SiteSurvey,
        settings: VolumeSettings,
    ) -> None:
        self.ratio = ratio
        weak = ~(survey.position_error() < _WEAK)
        if "x" in survey.electrodes:
            weak[:] = False
        good = ratio > 0
        if settings.negative:
            good[:] = True
        elif settings.negative is None:
            good |= weak
        self.good = good & np.isfinite(ratio)
        if self.good.sum() < _FEW:
            raise SurveyError(
                f"Only {self.good.sum()} measurements have a positive "
                "apparent resistivity. Check the places of the "
                "electrodes, and the sign of the values."
            )
        ratio = np.where(np.isfinite(ratio), ratio, 0.0)
        size = float(np.median(np.abs(ratio[self.good])))
        self.near = _NEAR_ZERO * size
        self.linear = weak | (ratio <= 0)
        away = np.hypot(ratio, 2 * self.near)
        self.error = np.where(
            self.linear,
            np.hypot(error * ratio, np.hypot(place, 0.01) * size)
            / away,
            np.hypot(error, place),
        )
        self.error[~self.good] = 1e3
        self.observed = self.bend(ratio)

    def bend(self, ratio: NDArray) -> NDArray:
        """Return the logarithms, or what takes their place."""
        near = self.near
        return np.where(
            self.linear,
            np.arcsinh(ratio / (2 * near)) + np.log(near),
            np.log(np.maximum(ratio, 1e-12)),
        )

    def back(self, values: NDArray) -> NDArray:
        """Return the ratios from ``bend``."""
        near = self.near
        flat = np.where(self.linear, values - np.log(near), 0.0)
        return np.where(
            self.linear,
            2 * near * np.sinh(np.clip(flat, -50, 50)),
            np.exp(values),
        )

    def slope(self, ratio: NDArray) -> NDArray:
        """Return the change of ``bend`` for one of the logarithm."""
        return np.where(
            self.linear, ratio / np.hypot(ratio, 2 * self.near), 1.0
        )

    def compare(
        self, ratio: NDArray, change: NDArray
    ) -> tuple[NDArray, NDArray]:
        """Return a response and its derivatives."""
        if self.linear.any():
            change *= self.slope(ratio)[:, None].astype(change.dtype)
        return self.bend(ratio), change
