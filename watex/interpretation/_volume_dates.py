"""Changes of a volume from one date to the next."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from copy import copy
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.base import clone

from ..api.docs import SHARED_DOCS
from ..api.registry import Reference, register
from ..api.typing import ArrayLike, NDArray, PathLike, SurveyLike
from ..base import BaseSurveyModel
from ..compat.sklearn import COUNT, FRACTION, POSITIVE, StrOptions
from ..decorators import with_docs
from ..exceptions import (
    ConvergenceWarning,
    SurveyError,
    ValidationError,
)
from ..inversion import (
    SmoothInversion,
    describe_large,
    from_size,
    invert_large,
    to_size,
)
from ..io import read_ert3d_dates
from ..processing._temperature import read_dates_of
from ..survey import SiteSurvey
from ..utils.validation import check_option
from ._block import UNITS, GroundBlock
from ._volume import ERT3D
from ._volume_parts import DOUBT, read_cells

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

_STYLES = ("smooth", "blocky")
_POLES = list("abmn")
# Fewer measurements in common than this can not show a change.
_FEW = 30
# A change is clear above this many times the effect of the errors,
# and above this part of the value: the smoothing also spreads a real
# change around it.
_CLEAR, _SMALL = 2.0, 0.05
# The same for the polarization, which is noisier: usual error as a
# part of the middle value, and smallest change.
_IP_ERROR, _IP_SMALL = 0.05, 0.1
# Electrodes closer than this part of the spacing are the same one.
_SAME = 0.1
_KINDS = ("change", "clear", "volume")
_IP_KINDS = ("ip_change", "ip_clear", "ip_volume")


@register(
    "ert.volume_dates",
    summary="Changes of a volume between dates",
    status="experimental",
    assumptions=(
        "The electrodes did not move. The errors that come back at "
        "each date cancel, such as those of a badly known position. "
        "A change of temperature also changes the resistivity, by "
        "about 2 percent for each degree. Give the temperatures to "
        "take it away. The polarization is not corrected."
    ),
    reference=Reference(
        authors=("LaBrecque, D. J.", "Yang, X."),
        year=2001,
        title=(
            "Difference inversion of ERT data: a fast inversion "
            "method for 3-D in situ monitoring"
        ),
        journal="Journal of Environmental and Engineering Geophysics",
        volume="6",
        pages="83-89",
        doi="10.4133/JEEG6.2.83",
    ),
)
@with_docs(SHARED_DOCS)
class TimeLapse3D(BaseSurveyModel):
    """Follow the volume of a site from one date to the next.

    The first survey gives a volume, as :class:`~watex.ERT3D` does.
    For each later date, only the change of the data is explained, by
    a change of the volume. So the errors that are the same at each
    date do not look like a change of the ground.

    Parameters
    ----------
    ert : ERT3D or IP3D, optional
        How to find the first volume. By default, ``ERT3D()``. With
        :class:`~watex.IP3D`, the change of the polarization is found
        too.
    change_error : float, default=0.01
        Usual error of the change between two dates, as a part of the
        value. It is smaller than that of one survey.
    ip_change_error : float, optional
        The same for the chargeability (mV/V) or the phase (mrad). By
        default, 5%% of its middle value.
    style : {"smooth", "blocky"}, default="smooth"
        ``"smooth"`` for gradual changes, ``"blocky"`` for changes
        with clear limits.
    max_iter : int, default=10
        Largest number of iterations for each date.
    %(verbose)s

    Attributes
    ----------
    ert_ : ERT3D
        The first volume.
    dates_ : list of str
        Names of the surveys. The first one is the reference.
    blocks_ : dict of GroundBlock
        The volume at each date.
    changes_ : dict of ndarray
        For each later date, the change of the resistivity since the
        first one (%%), with the shape of the volumes.
    clear_ : dict of ndarray
        The same, True where the change is more than 5%% and more than
        twice what the errors alone can give.
    ip_changes_, ip_clear_ : dict of ndarray or None
        With :class:`~watex.IP3D`, the same for the polarization. A
        change is clear above 10%%.
    quality_ : DataFrame
        One row for each later date: the measurements used, those
        that do not fit the others, the usual change of the data, and
        the misfit of that change (%%).
    n_dates_ : int
        Number of surveys.
    n_data_ : int
        Fewest measurements used for a date.
    misfit_ : float
        Largest misfit of the changes (%%).
    fit_log_ : list of str
        What WATex decided, and what to check.

    See Also
    --------
    TimeLapse : The same for one line.
    read_ert3d_dates : Read a file with several dates.

    Examples
    --------
    Salt water comes in the middle of a small grid:

    >>> import watex as wx
    >>> plan = wx.make_site_survey(rows=5, columns=8, spacing=1)
    >>> salt = wx.KnownVolume(30, easting=(2, 5), depth=(0.5, 2))
    >>> before = wx.Ground3D(100)
    >>> after = wx.Ground3D(100, zones=[salt])
    >>> sites = {
    ...     name: ground.simulate(plan, noise=0.005, random_state=i)
    ...     for i, (name, ground) in enumerate(
    ...         {"Monday": before, "Friday": after}.items()
    ...     )
    ... }
    >>> lapse = wx.TimeLapse3D().fit(sites)
    >>> zone = lapse.zone(easting=(2, 5), depth=(0.5, 2))
    >>> bool(zone.loc["Friday", "change"] < -20)
    True
    """

    _kind = "Time-lapse resistivity in 3D"
    _results: ClassVar[dict[str, str]] = {
        "n_dates": "",
        "n_data": "",
        "misfit": "%",
    }

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "ert": [ERT3D, None],
        "change_error": FRACTION,
        "ip_change_error": [*POSITIVE, None],
        "style": [StrOptions(_STYLES)],
        "max_iter": COUNT,
    }

    def __init__(
        self,
        ert: ERT3D | None = None,
        *,
        change_error: float = 0.01,
        ip_change_error: float | None = None,
        style: str = "smooth",
        max_iter: int = 10,
        verbose: int | bool | None = None,
    ) -> None:
        self.ert = ert
        self.change_error = change_error
        self.ip_change_error = ip_change_error
        self.style = style
        self.max_iter = max_iter
        self.verbose = verbose

    def fit(
        self,
        surveys: Mapping[str, SurveyLike | SiteSurvey]
        | Sequence[SurveyLike | SiteSurvey]
        | PathLike,
        *,
        temperatures: SurveyLike | Mapping[str, Any] | None = None,
        topography: SurveyLike | None = None,
        cell: float | None = None,
    ) -> TimeLapse3D:
        """Find the first volume, then its changes.

        Parameters
        ----------
        surveys : mapping, sequence, str or path-like
            The surveys in the order of time, at least two: files that
            :func:`~watex.read_ert3d` reads, or SiteSurvey. The keys
            of a mapping are the dates. Or one Res3dinv file with
            several dates.
        temperatures : str, path-like, DataFrame or mapping, optional
            Temperature of the ground at each date (°C). Either a
            table with ``date``, ``depth`` (m) and ``temperature``, as
            :func:`~watex.season_temperature` makes, or a dict: for
            each date, one number or a table with ``depth`` and
            ``temperature``.
        topography : str, path-like or DataFrame, optional
            As in :func:`~watex.read_ert3d`.
        cell : float, optional
            Side of the cells of the volumes (m), as in
            :meth:`ERT3D.fit <watex.ERT3D.fit>`.

        Returns
        -------
        TimeLapse3D
            The fitted object.
        """
        sites = read_ert3d_dates(surveys, topography=topography)
        names = [str(name) for name in sites]
        if len(names) < 2:
            raise ValidationError(
                "At least 2 surveys are needed to see a change, got "
                f"{len(names)}."
            )
        sites = list(sites.values())
        first = clone(self.ert) if self.ert is not None else ERT3D()
        self.ert_ = first.fit(sites[0], cell=cell)
        log = [f"{names[0]}: {text}" for text in first.fit_log_]
        self._heat = None
        if temperatures is not None:
            self._heat = read_dates_of(temperatures, names)
        self.dates_ = names
        self.blocks_ = {names[0]: first.block_}
        self.changes_, self.clear_ = {}, {}
        self.ip_ = getattr(first, "ip_", None)
        self.ip_changes_ = self.ip_clear_ = None
        if self.ip_ is not None:
            self.ip_changes_, self.ip_clear_ = {}, {}
        elif {"chargeability", "phase"} & set(sites[0].data):
            log.append(
                "The surveys have a polarization, which is not used. "
                "Give ert=IP3D() to follow it."
            )
        self.quality_ = pd.DataFrame()
        solver, blocks = first._grid.solver, first._blocks
        self._before = solver.measure(
            np.exp(first._model)[blocks.cell]
        )
        self._ip_before = None
        late = [
            name
            for name, site in zip(names[1:], sites[1:], strict=True)
            if not self._add(name, site, log)
        ]
        self._count(late)
        return self._finish(log)

    def add(
        self,
        name: str,
        survey: SurveyLike | SiteSurvey,
        *,
        temperature: float | pd.DataFrame | None = None,
        topography: SurveyLike | None = None,
    ) -> TimeLapse3D:
        """Add one later date. The others are not calculated again.

        Parameters
        ----------
        name : str
            The date, such as ``"2026-12-27"``.
        survey : str, path-like, DataFrame or SiteSurvey
            Its measurements.
        temperature : float or DataFrame, optional
            Temperature of the ground (°C), if the first dates have
            one: a number, or a table with ``depth`` and
            ``temperature``.
        topography : str, path-like or DataFrame, optional
            As in :func:`~watex.read_ert3d`.

        Returns
        -------
        TimeLapse3D
            The same object, with one more date.
        """
        self._check_fitted()
        name = str(name)
        if name in self.dates_:
            raise ValidationError(f"{name!r} is already a date.")
        if (temperature is None) != (self._heat is None):
            raise ValidationError(
                "Give a temperature for all the dates, or for none."
            )
        if self._heat is not None:
            self._heat |= read_dates_of({name: temperature}, [name])
        site = read_ert3d_dates({name: survey}, topography=topography)
        log = list(self.fit_log_)
        done = self._add(name, site[name], log)
        self.dates_ = [*self.dates_, name]
        self._count([] if done else [name])
        return self._finish(log)

    def _add(
        self, name: str, site: SiteSurvey, log: list[str]
    ) -> bool:
        """Add one date. Return if it converged."""
        first = self.ert_
        block, blocks = first.block_, first._blocks
        warm = np.zeros(blocks.count)
        if self._heat is not None:
            depth = blocks.centers[:, 2]
            warm = np.log(
                self._heat[name](depth)
                / self._heat[self.dates_[0]](depth)
            )
        match = _match(first.survey_, site)
        found, noise, table = self._compare(
            name, site, match, warm, log
        )
        moved = read_cells(block, blocks, found.model)
        noise = read_cells(block, blocks, noise)
        later = copy(block)
        later.values = {
            "resistivity": block.values["resistivity"] * np.exp(moved)
        }
        self.changes_[name] = 100 * np.expm1(moved)
        self.clear_[name] = np.abs(moved) > np.maximum(
            _CLEAR * noise, _SMALL
        )
        if self.ip_ is not None:
            table |= self._compare_ip(
                name, site, match, warm + found.model, later, log
            )
        self.blocks_[name] = later
        self.quality_ = pd.concat(
            [self.quality_, pd.DataFrame(table, index=[name])]
        )
        return bool(found.converged)

    def _count(self, late: list[str]) -> None:
        """Update the numbers of the summary, and warn."""
        self.n_dates_ = len(self.dates_)
        self.n_data_ = int(self.quality_["n_data"].min())
        self.misfit_ = float(self.quality_["misfit"].max())
        if late:
            warnings.warn(
                f"The change still moved after {self.max_iter} "
                f"iterations for {', '.join(late)}. Increase "
                "`max_iter`.",
                ConvergenceWarning,
                stacklevel=4,
            )

    def _compare(
        self,
        name: str,
        site: SiteSurvey,
        match: tuple[NDArray, NDArray],
        warm: NDArray,
        log: list[str],
    ) -> tuple[SmoothInversion, NDArray, dict[str, float]]:
        """Find the change of each block, as a logarithm.

        ``warm`` is the change that the temperature explains. It is in
        the calculation from the start, because a volume is too
        blurred to take it away afterwards.
        """
        first, day = self.ert_, self.dates_[0]
        if site.water != first.survey_.water:
            raise SurveyError(
                f"{name!r} and {day!r} do not have the same water "
                "over the electrodes. A change of the water would "
                "look like a change of the ground. Invert each date "
                "alone with ERT3D."
            )
        rows, there = match
        ratio = (
            site.data["resistance"].to_numpy()[there]
            / first.survey_.data["resistance"].to_numpy()[rows]
        )
        # No logarithm for a value that changes its sign, and no
        # change to trust where the voltages nearly cancel.
        good = (ratio > 0) & ~first._data.linear[rows]
        good &= first._data.good[rows]
        rows, moved = rows[good], np.log(ratio[good])
        if len(rows) < _FEW:
            raise SurveyError(
                f"{name!r} has only {len(rows)} usable measurements "
                f"in common with {day!r}. At least {_FEW} are needed, "
                "with the electrodes at the same places."
            )
        if len(rows) < 0.8 * first.n_data_:
            log.append(
                f"{name}: {len(rows)} of the {first.n_data_} "
                "measurements of the first date are there too, and "
                "clear enough. Only these can show a change."
            )
        blocks, solver = first._blocks, first._grid.solver
        before = np.log(np.abs(self._before[rows]))
        base = first._model + warm

        def derive(change: NDArray) -> tuple[NDArray, NDArray]:
            response, slope = solver.sensitivity(
                np.exp(base + change)[blocks.cell],
                blocks.cell,
                blocks.count,
            )
            return np.log(np.abs(response[rows])), slope[rows]

        error = np.full(len(rows), float(self.change_error))
        found = invert_large(
            derive,
            before + moved,
            error=error,
            links=blocks.links,
            start=np.zeros(blocks.count),
            robust=True,
            blocky=self.style == "blocky",
            max_iter=self.max_iter,
        )
        left = moved - (found.predicted - before)
        misfit = np.sqrt(np.average(left**2, weights=found.weight))
        table = {
            "n_data": len(rows),
            "n_doubtful": int((found.weight < DOUBT).sum()),
            "data_change": 100 * np.sqrt(np.mean(moved**2)),
            "misfit": 100 * misfit,
        }
        if misfit > 2 * self.change_error:
            log.append(
                f"{name}: the change of the data is explained only "
                f"within {misfit:.1%}. Increase `change_error`, or "
                "check the contacts of the electrodes."
            )
        return found, self._find_noise(found, error), table

    def _find_noise(
        self, found: SmoothInversion, error: NDArray
    ) -> NDArray:
        """Return how much the errors alone move each block."""
        blocks = self.ert_._blocks
        group = blocks.group()
        noise = describe_large(
            found,
            error,
            blocks.links,
            group,
            blocky=self.style == "blocky",
        )[2]
        return noise[group]

    def _compare_ip(
        self,
        name: str,
        site: SiteSurvey,
        match: tuple[NDArray, NDArray],
        change: NDArray,
        later: GroundBlock,
        log: list[str],
    ) -> dict[str, float]:
        """Find the change of the polarization of each block."""
        first, kind = self.ert_, self.ip_
        day = self.dates_[0]
        if kind not in site.data:
            raise SurveyError(
                f"{name!r} has no {kind}, and {day!r} has one. Give "
                "ert=ERT3D() to follow the resistivity only."
            )
        rows, there = match
        old = to_size(first.survey_.data[kind].to_numpy()[rows], kind)
        new = to_size(site.data[kind].to_numpy()[there], kind)
        good = np.isfinite(old) & np.isfinite(new)
        good &= first._data.good[rows] & ~first._data.linear[rows]
        rows, old, new = rows[good], old[good], new[good]
        if len(rows) < _FEW:
            raise SurveyError(
                f"{name!r} has only {len(rows)} values of the {kind} "
                f"in common with {day!r}. At least {_FEW} are needed."
            )
        blocks, solver = first._blocks, first._grid.solver
        size = np.exp(first._ip_model)

        def look(model: NDArray) -> NDArray:
            return solver.sensitivity(
                np.exp(model)[blocks.cell], blocks.cell, blocks.count
            )[1]

        if self._ip_before is None:
            self._ip_before = look(first._model) @ size
        slope = look(first._model + change)[rows]
        slope *= size.astype(slope.dtype)

        def derive(model: NDArray) -> tuple[NDArray, NDArray]:
            part = slope * np.exp(model).astype(slope.dtype)
            return part.sum(axis=1, dtype=float), part

        # The errors that come back at each date are in both surveys,
        # so only their difference counts.
        error = (
            _IP_ERROR * float(np.median(old))
            if self.ip_change_error is None
            else self.ip_change_error / 1000
        )
        errors = np.full(len(rows), error)
        observed = self._ip_before[rows] + new - old
        found = invert_large(
            derive,
            observed,
            error=errors,
            links=blocks.links,
            start=np.zeros(blocks.count),
            robust=True,
            blocky=self.style == "blocky",
            max_iter=2 * self.max_iter,
        )
        left = found.predicted - observed
        misfit = np.sqrt(np.average(left**2, weights=found.weight))
        if misfit > 2 * error:
            log.append(
                f"{name}: the change of the {kind} is explained only "
                f"within {1000 * misfit:.2g}. Increase "
                "`ip_change_error`."
            )
        block = first.block_
        sign = -1 if kind == "phase" else 1
        moved = read_cells(block, blocks, found.model)
        noise = read_cells(
            block, blocks, self._find_noise(found, errors)
        )
        start = to_size(sign * block.values[kind], kind)
        value = sign * from_size(start * np.exp(moved), kind)
        later.values[kind] = value
        with np.errstate(invalid="ignore", divide="ignore"):
            self.ip_changes_[name] = 100 * (
                value / block.values[kind] - 1
            )
        self.ip_clear_[name] = np.abs(moved) > np.maximum(
            _CLEAR * noise, _IP_SMALL
        )
        return {"ip_misfit": 1000 * float(misfit)}

    def zone(
        self,
        easting: tuple[float, float] | None = None,
        northing: tuple[float, float] | None = None,
        depth: tuple[float, float] | None = None,
    ) -> pd.DataFrame:
        """Return the history of a zone.

        Parameters
        ----------
        easting, northing, depth : (float, float), optional
            Limits of the zone (m). By default, all of the volume.

        Returns
        -------
        DataFrame
            One row for each date: the mean ``resistivity`` of the
            zone (ohm.m), its ``change`` since the first date (%), and
            ``clear``: the part of the zone where the change is more
            than the errors can give. With a polarization, its mean
            value, ``ip_change`` and ``ip_clear`` too.
        """
        self._check_fitted()
        block = self.ert_.block_
        inside = np.isfinite(block.values["resistivity"])
        axes = (block.depth, block.northing, block.easting)
        limits = (depth, northing, easting)
        for i, (axis, ends) in enumerate(
            zip(axes, limits, strict=True)
        ):
            if ends is None:
                continue
            low, high = ends
            keep = (axis >= low) & (axis <= high)
            shape = [-1 if j == i else 1 for j in range(3)]
            inside &= keep.reshape(shape)
        if not inside.any():
            raise ValidationError(
                "The volume has no cell in this zone. It goes from "
                f"{block.easting[0]:g} to {block.easting[-1]:g} m to "
                f"the east, from {block.northing[0]:g} to "
                f"{block.northing[-1]:g} m to the north, and down to "
                f"{block.depth[-1]:.3g} m."
            )

        def means(name: str) -> NDArray:
            values = [b.values[name][inside] for b in volumes]
            if name == "resistivity":
                return np.exp(np.mean(np.log(values), axis=1))
            return np.mean(values, axis=1)

        def part(tables: dict[str, NDArray]) -> list[float]:
            later = [tables[d][inside].mean() for d in self.dates_[1:]]
            return [0.0, *later]

        volumes = [self.blocks_[date] for date in self.dates_]
        mean = means("resistivity")
        out = pd.DataFrame(
            {
                "resistivity": mean,
                "change": 100 * (mean / mean[0] - 1),
                "clear": part(self.clear_),
            },
            index=pd.Index(self.dates_, name="date"),
        )
        if self.ip_ is not None:
            mean = means(self.ip_)
            out[self.ip_] = mean
            out["ip_change"] = 100 * (mean / mean[0] - 1)
            out["ip_clear"] = part(self.ip_clear_)
        return out

    def save(self, path: PathLike, date: str | None = None) -> Path:
        """Write the volume of a date, and its change.

        Parameters
        ----------
        path : str or path-like
            ``.vtk`` for ParaView, or ``.csv`` for a table.
        date : str, optional
            One of ``dates_``. By default, the last one.

        Returns
        -------
        Path
            The file. ``change`` is in percent, and ``clear`` is 1
            where the errors can not explain it.
        """
        self._check_fitted()
        date = check_option(
            date or self.dates_[-1], self.dates_, "date"
        )
        more = {}
        if date in self.changes_:
            more["change"] = self.changes_[date]
            more["clear"] = self.clear_[date]
            if self.ip_ is not None:
                more["ip_change"] = self.ip_changes_[date]
                more["ip_clear"] = self.ip_clear_[date]
        return self.blocks_[date].save(path, **more)

    def plot(
        self,
        dates: str | Sequence[str] | None = None,
        *,
        kind: str = "change",
        depths: ArrayLike | None = None,
        levels: ArrayLike | None = None,
        axes: Sequence[Axes] | None = None,
    ) -> Figure:
        """Draw maps of the changes, at several depths.

        Parameters
        ----------
        dates : str or list of str, optional
            The dates to draw. By default, all of them.
        kind : str, default="change"
            ``"change"`` since the first date (%), ``"clear"`` for
            the same without what the errors can explain, or
            ``"volume"`` for the resistivity. With a polarization,
            also ``"ip_change"``, ``"ip_clear"`` and
            ``"ip_volume"``.
        depths : array-like, optional
            Depths of the maps (m). By default, WATex chooses three.
        levels : array-like, optional
            Limits between the colors.
        axes : sequence of matplotlib Axes, optional
            Axes to draw on: for each date, one for each depth.

        Returns
        -------
        matplotlib Figure
            One column for each date, one row for each depth.
        """
        from ..plotting import draw_depths

        self._check_fitted()
        kinds = _KINDS if self.ip_ is None else _KINDS + _IP_KINDS
        kind = check_option(kind, kinds, "kind")
        whole = kind.endswith("volume")
        known = self.dates_ if whole else self.dates_[1:]
        if dates is None:
            dates = known
        elif isinstance(dates, str):
            dates = [dates]
        dates = [check_option(str(d), known, "date") for d in dates]
        name = self.ip_ if kind.startswith("ip_") else "resistivity"
        if whole:
            tables = {d: self.blocks_[d].values[name] for d in dates}
            label = UNITS[name]
        else:
            ip = name != "resistivity"
            tables = self.ip_changes_ if ip else self.changes_
            clear = self.ip_clear_ if ip else self.clear_
            tables = {d: tables[d] for d in dates}
            if kind.endswith("clear"):
                tables = {
                    d: np.where(clear[d] | np.isnan(v), v, 0.0)
                    for d, v in tables.items()
                }
            label = f"Change since {self.dates_[0]} (%)"
            if ip:
                label = f"{name.capitalize()}: " + label.lower()
        return draw_depths(
            self.ert_.block_,
            tables,
            depths=depths,
            levels=levels,
            label=label,
            log=whole and name == "resistivity",
            change=not whole,
            electrodes=self.ert_.survey_.points,
            axes=axes,
        )


def _match(
    first: SiteSurvey, other: SiteSurvey
) -> tuple[NDArray, NDArray]:
    """Return the rows of the measurements that both sites have.

    The electrodes are compared by their places, because a file can
    give them other numbers. The current and the voltage can change
    places.
    """
    if "resistance" not in other.data:
        raise SurveyError("One of the surveys has no measurements.")
    away, near = cKDTree(first.points).query(other.points)
    same = np.where(away <= _SAME * first.spacing, near, -2)
    # Last, the electrode that is far away.
    same = np.append(same, np.int64(-1))
    count = len(first.points) + 2
    tables = []
    for survey, number in (
        (first, np.append(np.arange(count - 2), np.int64(-1))),
        (other, same),
    ):
        rows = number[survey.data[_POLES].to_numpy()]
        lost = (rows == -2).any(axis=1)
        pairs = []
        sign = np.ones(len(rows), int)
        for two in (rows[:, :2], rows[:, 2:]):
            low, high = np.sort(two, axis=1).T
            sign *= np.where(two[:, 0] == low, 1, -1)
            pairs.append((low + 1) * count + high + 1)
        key = np.sort(np.column_stack(pairs), axis=1)
        table = pd.DataFrame(
            {
                "one": key[:, 0],
                "two": key[:, 1],
                "sign": sign,
                "row": np.arange(len(rows)),
            }
        )[~lost]
        tables.append(table.drop_duplicates(["one", "two", "sign"]))
    both = tables[0].merge(tables[1], on=["one", "two", "sign"])
    return both["row_x"].to_numpy(), both["row_y"].to_numpy()
