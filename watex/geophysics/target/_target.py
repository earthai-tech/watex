"""A target on a section, from two properties of the ground."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Real
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd
from scipy.spatial import KDTree
from scipy.special import expit
from sklearn.utils import check_random_state

from ...api.docs import SHARED_DOCS
from ...api.progress import current_tracker
from ...api.registry import Reference, register
from ...api.typing import NDArray, Stations, SurveyLike
from ...base import BaseSurveyModel
from ...compat.sklearn import (
    FRACTION,
    SEED,
    Interval,
    StrOptions,
    whole_from,
)
from ...decorators import with_docs
from ...exceptions import SurveyError, ValidationError
from ...io import read_ert
from ..madf._line import Line, join_zones
from ._read import read_one
from ._types import find_types
from ._wells import (
    NEAR,
    choose_points,
    learn,
    read_wells,
    try_wells,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ...survey import ElectricalSurvey
    from ..ert import ERT

    Limits = tuple[float | None, float | None]

#: Usual limits of each target: ohm.m, then mV/V.
TARGETS: dict[str, dict[str, tuple[float | None, float | None]]] = {
    "leachate": {
        "resistivity": (None, 10.0),
        "chargeability": (10.0, None),
    },
}
_UNITS = {
    "resistivity": "ohm.m",
    "chargeability": "mV/V",
    "phase": "mrad",
}
# Decades from a limit where the score goes from 0.5 to 0.73. At
# twice the limit, it is 0.95.
_SOFT = 0.1
# Below this, a polarization is only noise (mV/V or mrad).
_NOISE = 0.5
# Percentiles of the sections. They are wide because the sections can
# come from two beliefs, as in `Ensemble`.
_SPAN = 2.5, 50, 97.5


@register(
    "ert.target_section",
    summary="Leachate or another target, from resistivity and IP",
    status="experimental",
    assumptions=(
        "The target differs from the other grounds by its resistivity "
        "and its polarization together. A clay that is as conductive "
        "and as polarized as leachate looks the same."
    ),
    reference=Reference(
        authors=("De Donno, G.", "Melegari, D.", "Piegari, E."),
        year=2026,
        title=(
            "Well-constrained LDA and SVM classification of ERT/IP "
            "data for leachate mapping in urban landfills"
        ),
        journal="Waste Management",
        volume="222",
        pages="115630",
        doi="10.1016/j.wasman.2026.115630",
    ),
)
@with_docs(SHARED_DOCS)
class TargetSection(BaseSurveyModel):
    """Find leachate, or another target, from several properties.

    One property is often not enough: leachate, clay and salt water
    all have a low resistivity. ``TargetSection`` reads the
    resistivity and the polarization of each block together, gives it
    a score from 0 to 1, and joins the blocks above ``threshold``.

    Without wells, the limits of the target decide. With ``wells`` in
    :meth:`fit`, the logs of the wells do, and :meth:`check_wells`
    hides each well in turn to say how good the answer is.

    Parameters
    ----------
    target : {"leachate"}, default="leachate"
        What you look for. It gives the usual limits: below 10 ohm.m
        and above 10 mV/V for ``"leachate"``. Your own limits replace
        all of them.
    resistivity : tuple of float, optional
        Your lowest and highest resistivity of the target (ohm.m).
        ``None`` is no limit: ``(None, 8)``.
    polarization : tuple of float, optional
        Your lowest and highest chargeability (mV/V), or size of the
        phase (mrad) if the survey measured it.
    method : {"limits", "types"}, default="limits"
        How to use the limits. ``"limits"`` compares each block with
        them. ``"types"`` first groups the blocks that are alike, with
        fuzzy clustering, then keeps the types whose center is inside
        the limits. With wells, it is not used.
    n_types : int, default=8
        Number of types of ground, for ``method="types"``.
    fuzziness : float, default=1.5
        How much the types can overlap: near 1, each block has one
        type only.
    rule : {"svm", "lda"}, default="svm"
        What learns from the wells: a support vector machine, whose
        border can be curved, or a linear discriminant analysis, whose
        border is straight.
    threshold : float, default=0.5
        Score from which a block belongs to the target.
    %(random_state)s
    %(verbose)s

    Attributes
    ----------
    table_ : DataFrame
        One row for each block that the measurements describe: its
        ``line``, ``x``, ``depth`` and ``elevation`` (m), its
        properties, ``normalized``: the polarization divided by the
        resistivity (mS/m), the ``score``, and if it is ``found``.
        With wells, ``known`` is False where the ground looks like
        nothing that a well met: the wells can not decide there. With
        types, ``type`` is the main type of the block, and
        ``membership`` how much it belongs to it. After
        :meth:`~watex.ERT.explore`, ``chance`` is the part of the
        sections where the block is found.
    zones_ : DataFrame
        Blocks found that touch, the strongest zone first: its line,
        its limits (m), its number of points, its mean score and
        properties, and its mean ``chance`` if there is one.
    area_ : DataFrame or None
        After ``explore``, the area of the target on each line (m2):
        ``found`` on the best section, and ``low``, ``median`` and
        ``high``. At least 90 percent of the sections are between
        ``low`` and ``high``.
    types_ : DataFrame or None
        For each type of ground: its mean properties, its ``share`` of
        the blocks, and if it is the ``target``.
    wells_ : DataFrame or None
        The wells, as they were read.
    limits_ : dict
        The limits that were used. Empty with wells.
    n_points_, n_found_, n_zones_ : int
        How many there are.
    share_ : float
        Part of the blocks that belongs to the target (%%).
    fit_log_ : list of str
        What WATex decided, and what to check.

    See Also
    --------
    MADF : What is unusual on a line, from the resistivity alone.
    TargetBodies : Volume of a target in a block of the ground.

    Notes
    -----
    The score is not a probability. It says how well a block follows
    the limits, belongs to the types, or looks like the wells.

    Examples
    --------
    >>> import watex as wx
    >>> plan = wx.make_survey("dipole_dipole", n_electrodes=24)
    >>> mesh = wx.Mesh2D.from_survey(plan)
    >>> rho, part = mesh.fill(30), mesh.fill(5)
    >>> leachate = mesh.box(x=(30, 55), depth=(4, 12))
    >>> clay = mesh.box(x=(75, 95), depth=(4, 12))
    >>> rho[leachate], part[leachate] = 3, 40
    >>> rho[clay] = 4
    >>> ground = wx.Ground2D(mesh, rho, chargeability=part)
    >>> line = ground.simulate(plan, random_state=0)
    >>> found = wx.TargetSection().fit(line)
    >>> found.n_zones_
    1
    >>> bool(found.zones_.loc[1, "x_to"] < 65)
    True
    """

    _kind = "Target on a section"
    _reader = staticmethod(read_ert)
    _results: ClassVar[dict[str, str]] = {
        "n_points": "",
        "n_found": "",
        "n_zones": "",
        "share": "%",
    }

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "target": [StrOptions(TARGETS)],
        # Checked with their content, at the start of `fit`.
        "resistivity": "no_validation",
        "polarization": "no_validation",
        "method": [StrOptions(("limits", "types"))],
        "n_types": [whole_from(2)],
        "fuzziness": [Interval(Real, 1, None, closed="neither")],
        "rule": [StrOptions(("svm", "lda"))],
        "threshold": FRACTION,
        "random_state": SEED,
    }

    def __init__(
        self,
        *,
        target: str = "leachate",
        resistivity: Limits | None = None,
        polarization: Limits | None = None,
        method: str = "limits",
        n_types: int = 8,
        fuzziness: float = 1.5,
        rule: str = "svm",
        threshold: float = 0.5,
        random_state: int | np.random.RandomState | None = None,
        verbose: int | bool | None = None,
    ) -> None:
        self.target = target
        self.resistivity = resistivity
        self.polarization = polarization
        self.method = method
        self.n_types = n_types
        self.fuzziness = fuzziness
        self.rule = rule
        self.threshold = threshold
        self.random_state = random_state
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        data: (
            SurveyLike | ElectricalSurvey | ERT | Mapping[str, Any]
        ),
        *,
        wells: SurveyLike | None = None,
        topography: SurveyLike | None = None,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> TargetSection:
        """Find the target on one line, or on several together.

        Parameters
        ----------
        data : IP, ERT, survey, str, path-like, DataFrame or mapping
            A fitted :class:`~watex.IP`, which is the best choice
            because you checked it. A survey or a file is inverted
            first. A table with ``x``, ``depth``, ``resistivity`` and
            ``chargeability`` is a section from another program. For
            several lines, give a name to each one:
            ``{"L1": ip1, "L2": ip2}``.
        wells : str, path-like or DataFrame, optional
            What the wells met, one row for each part of a well:
            ``x`` (m along the line), ``top`` and ``bottom`` (m), and
            ``target``: 1 where the target is, 0 where it is not. Add
            ``line`` if there are several, and ``site`` for the name
            of the well.
        topography : str, path-like or DataFrame, optional
            For one file, or for a table: ``x`` and ``elevation`` (m)
            of the ground.
        %(columns)s
        %(sheet)s

        Returns
        -------
        TargetSection
            The fitted object.
        """
        log: list[str] = []
        own = self._own_limits()
        self._lines = read_sections(
            data,
            log,
            topography=topography,
            columns=columns,
            sheet=sheet,
        )
        table = join_lines(self._lines)
        self._names = [n for n in _UNITS if n in table]
        self.types_ = self.wells_ = self._rule = None
        self.limits_: dict[str, Any] = {}
        features = self._features(table)
        with current_tracker().stage("target"):
            if wells is not None:
                self._learn(table, features, wells, own, log)
            else:
                self.limits_ = self._find_limits(own, log)
                if self.method == "types":
                    self._group(table, features, log)
        self._rate(table, features)
        self.area_ = self._explore(self._lines, table)
        self.table_ = table
        self.zones_ = self._join_zones(table)
        self.n_points_ = len(table)
        self.n_found_ = int(table["found"].sum())
        self.n_zones_ = len(self.zones_)
        self.share_ = float(100 * table["found"].mean())
        self._explain(table, log)
        return self._finish(log)

    def _own_limits(self) -> dict[str, tuple]:
        """Return the limits of the user, after a check."""
        own = {}
        for name in ("resistivity", "polarization"):
            value = getattr(self, name)
            if value is not None:
                own[name] = _check_limits(name, value)
        return own

    def _find_limits(
        self, own: dict[str, tuple], log: list[str]
    ) -> dict[str, tuple]:
        """Return the limits with the names of the properties."""
        measured = next((n for n in self._names[1:]), None)
        if not own:
            limits = TARGETS[self.target]
            if measured != "chargeability":
                raise SurveyError(
                    f"The usual limits of {self.target} need a "
                    "chargeability, and these data have "
                    + (
                        "a phase"
                        if measured
                        else "only a resistivity, which can not "
                        "separate leachate from clay"
                    )
                    + ". Give your own limits with `resistivity` and "
                    "`polarization`, or the wells."
                )
            log.append(
                f"Usual limits of {self.target}: "
                f"{_describe(limits)}. Change them for your site."
            )
            return dict(limits)
        if "polarization" in own:
            if measured is None:
                raise SurveyError(
                    "`polarization` needs a chargeability or a phase. "
                    "These data have only a resistivity."
                )
            own = {
                measured if n == "polarization" else n: v
                for n, v in own.items()
            }
        return own

    def _features(self, table: pd.DataFrame) -> NDArray:
        """Return the logarithms of the properties."""
        return np.column_stack(
            [
                np.log10(
                    table[name]
                    if name == "resistivity"
                    else table[name].abs().clip(lower=_NOISE)
                )
                for name in self._names
            ]
        )

    def _learn(
        self,
        table: pd.DataFrame,
        features: NDArray,
        wells: SurveyLike,
        own: dict[str, tuple],
        log: list[str],
    ) -> None:
        if own:
            log.append(
                "The wells decide, so your limits are not used."
            )
        self.wells_ = read_wells(wells, [*self._lines], log)
        picked, real, _ = choose_points(
            table, self._lines, self.wells_, log
        )
        self._rule = learn(features[picked], real, self.rule)
        self._met = features[picked]

    def _group(
        self, table: pd.DataFrame, features: NDArray, log: list[str]
    ) -> None:
        self._types = find_types(
            features,
            self.n_types,
            self.fuzziness,
            check_random_state(self.random_state),
        )
        share = self._types.share(features)
        center = self._types.center(features, share)
        inside = self._compare(center) > 0.5
        self._is_target = inside
        types = pd.DataFrame(10**center, columns=self._names)
        if len(self._names) > 1:
            types["normalized"] = (
                types[self._names[1]] / types["resistivity"]
            )
        types["share"] = 100 * share.mean(axis=0)
        types["target"] = inside
        types.index = pd.RangeIndex(1, len(types) + 1, name="type")
        self.types_ = types
        if not inside.any():
            near = int(np.argmax(self._compare(center)))
            values = ", ".join(
                f"{types.iloc[near][n]:.3g} {_UNITS[n]}"
                for n in self._names
            )
            log.append(
                "No type of ground is inside the limits. The nearest "
                f"one is type {near + 1}, with {values}."
            )

    def _compare(self, features: NDArray) -> NDArray:
        """Return the score of the weakest property of each row."""
        out = np.ones(len(features))
        for name, (low, high) in self.limits_.items():
            value = features[:, self._names.index(name)]
            if low is not None:
                far = (value - np.log10(low)) / _SOFT
                out = np.minimum(out, expit(far))
            if high is not None:
                far = (np.log10(high) - value) / _SOFT
                out = np.minimum(out, expit(far))
        return out

    def _rate(self, table: pd.DataFrame, features: NDArray) -> None:
        """Add the score of each point, and what comes with it."""
        if self._rule is None and self.types_ is not None:
            share = self._types.share(features)
            table["type"] = share.argmax(axis=1) + 1
            table["membership"] = share.max(axis=1)
        table["score"] = self._score(features)
        table["found"] = table["score"] > self.threshold
        if self._rule is not None:
            table["known"] = _near(features, self._met)
            table["found"] &= table["known"]

    def _score(self, features: NDArray) -> NDArray:
        if self._rule is not None:
            return self._rule(features)
        if self.types_ is None:
            return self._compare(features)
        share = self._types.share(features)
        return share[:, self._is_target].sum(axis=1)

    def _explore(
        self, lines: dict[str, Line], table: pd.DataFrame
    ) -> pd.DataFrame | None:
        """Look for the target in each section that is possible."""
        lines = {n: line for n, line in lines.items() if line.drawn}
        if not lines:
            return None
        chance = pd.Series(np.nan, table.index)
        rows = {}
        for name, line in lines.items():
            here = (table["line"] == name).to_numpy()
            found = np.array(
                [
                    self._find_in(
                        dict(zip(line.drawn, each, strict=True))
                    )
                    for each in zip(*line.drawn.values(), strict=True)
                ]
            )
            chance[here] = found.mean(axis=0)
            best = table.loc[here, "found"] @ line.area
            ends = np.percentile(found @ line.area, _SPAN)
            rows[name] = [best, *ends]
        table["chance"] = chance
        out = pd.DataFrame.from_dict(
            rows,
            orient="index",
            columns=["found", "low", "median", "high"],
        )
        return out.rename_axis("line")

    def _find_in(self, section: Mapping[str, NDArray]) -> NDArray:
        features = self._features(pd.DataFrame(section))
        found = self._score(features) > self.threshold
        if self._rule is not None:
            found &= _near(features, self._met)
        return found

    def _join_zones(self, table: pd.DataFrame) -> pd.DataFrame:
        parts = []
        for name, line in self._lines.items():
            own = table[table["line"] == name].reset_index(drop=True)
            own = own.assign(anomaly=own["found"], ratio=1.0)
            zones = join_zones(line, own).drop(columns="ratio")
            more = ["chance"] if "chance" in own else []
            for each in [*self._names[1:], *more]:
                zones[each] = [
                    own.loc[_in_zone(own, zone), each].mean()
                    for _, zone in zones.iterrows()
                ]
            zones.insert(0, "line", name)
            parts.append(zones)
        # A line without any zone has no type of number.
        zones = pd.concat([p for p in parts if len(p)] or parts[:1])
        weight = (zones["points"] * zones["score"]).to_numpy(float)
        zones = zones.iloc[np.argsort(-weight, kind="stable")]
        zones.index = pd.RangeIndex(1, len(zones) + 1, name="zone")
        return zones

    def _explain(self, table: pd.DataFrame, log: list[str]) -> None:
        if "known" in table and not table["known"].all():
            part = 100 * (~table["known"]).mean()
            log.append(
                f"{part:.0f} % of the blocks look like nothing that "
                "a well met, so they are not decided. See `known`."
            )
        if not self.n_found_ and self.types_ is None:
            log.append("No block belongs to the target.")
        if len(self._names) == 1:
            log.append(
                "Only the resistivity was used. Clay, salt water and "
                "leachate can look the same."
            )

    @with_docs(SHARED_DOCS)
    def predict(
        self,
        data: (
            SurveyLike | ElectricalSurvey | ERT | Mapping[str, Any]
        ),
        *,
        topography: SurveyLike | None = None,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> pd.DataFrame:
        """Find the target on other lines, with what was learned here.

        Parameters
        ----------
        data : IP, ERT, survey, str, path-like, DataFrame or mapping
            As in :meth:`fit`.
        topography : str, path-like or DataFrame, optional
            As in :meth:`fit`.
        %(columns)s
        %(sheet)s

        Returns
        -------
        DataFrame
            As ``table_``.
        """
        self._check_fitted()
        return self._predict(
            data, topography=topography, columns=columns, sheet=sheet
        )[1]

    def _predict(
        self, data: Any, **reading: Any
    ) -> tuple[dict[str, Line], pd.DataFrame]:
        lines = read_sections(data, [], **reading)
        table = join_lines(lines)
        lost = [n for n in self._names if n not in table]
        if lost:
            raise SurveyError(
                f"The first lines have a {lost[0]}, and this one has "
                "none."
            )
        self._rate(table, self._features(table))
        self._explore(lines, table)
        return lines, table

    def check_wells(
        self, wells: SurveyLike | None = None
    ) -> pd.DataFrame:
        """Compare the answer with wells that it did not see.

        Parameters
        ----------
        wells : str, path-like or DataFrame, optional
            Wells that were not given to :meth:`fit`, in the same
            form. By default, each well of ``fit`` is hidden in turn,
            the others learn, and predict it.

        Returns
        -------
        DataFrame
            One row for each well: its number of ``points``, how many
            are in the target (``real``), how many of these were
            ``found``, the number of ``false_alarms``, of points that
            were ``not_decided``, and the points that are
            ``right`` (%%), with ``right_resistivity``: the same with
            the resistivity alone. ``frame.attrs`` has the ``recall``,
            the ``precision`` and the ``accuracy`` of all the wells
            together (%%).

        Notes
        -----
        The points of one well are alike, so only whole wells are
        hidden. With three or four wells, the numbers say if the
        answer is good or bad, and not more.
        """
        self._check_fitted()
        if wells is None and self.wells_ is None:
            raise ValidationError(
                "This target was found without wells. Give them: "
                "check_wells(wells)."
            )
        log: list[str] = []
        given = (
            self.wells_
            if wells is None
            else read_wells(wells, [*self._lines], log)
        )
        chosen = choose_points(self.table_, self._lines, given, log)
        out = try_wells(
            chosen,
            self._features(self.table_),
            self.table_,
            self.threshold,
            rule=self.rule,
            hide=wells is None,
        )
        out.attrs["log"] = log
        return out

    @with_docs(SHARED_DOCS)
    def plot(
        self,
        kind: str | Sequence[str] = "score",
        ax: Axes | Sequence[Axes] | None = None,
        *,
        line: str | None = None,
        data: Any = None,
        smooth: float = 0.7,
        contours: bool = True,
        colors: str | None = None,
        title: str | None = None,
        stations: Stations = False,
    ) -> Axes | Figure:
        """Draw where the target is, under the ground of a line.

        Parameters
        ----------
        kind : str or list of str, default="score"
            ``"score"``; ``"resistivity"``; ``"polarization"``;
            ``"normalized"``; or, for ``method="types"``, ``"type"``
            and ``"membership"``. After :meth:`~watex.ERT.explore`,
            ``"chance"``. Give a list to draw several of
            them. ``"all"`` draws the properties above the score.
        ax : matplotlib Axes or sequence of them, optional
            Axes to draw on, one for each view. New ones are created
            by default.
        line : str, optional
            Name of the line, if there are several. The first one by
            default.
        data : optional
            Another line, as in :meth:`predict`.
        smooth : float, default=0.7
            How far each point spreads, in number of points. 0 joins
            the points without smoothing. ``table_`` does not change.
        contours : bool, default=True
            Draw a thick line around the target.
        colors : str, optional
            A Matplotlib colormap for the score, such as ``"jet"``.
        title : str, optional
            Name of the line on the figure.
        %(stations)s

        Returns
        -------
        matplotlib Axes for one view, Figure for several
        """
        from ._draw import Drawing, draw

        self._check_fitted()
        lines, table = (
            (self._lines, self.table_)
            if data is None
            else self._predict(data)
        )
        name = next(iter(lines)) if line is None else line
        if name not in lines:
            raise ValidationError(
                f"There is no line {name!r}. The lines are: "
                f"{', '.join(lines)}."
            )
        return draw(
            Drawing(
                line=lines[name],
                table=table[table["line"] == name].reset_index(
                    drop=True
                ),
                polarization=(
                    self._names[1] if len(self._names) > 1 else None
                ),
                threshold=self.threshold,
                wells=self._wells_of(name, data is not None),
                types=self.types_,
                target=(
                    "the target"
                    if self.wells_ is not None or self._own_limits()
                    else self.target
                ),
                name=lines[name].name if title is None else title,
                smooth=smooth,
                contours=contours,
                colors=colors,
                stations=stations,
            ),
            kind,
            ax,
        )

    def _wells_of(self, name: str, other: bool) -> pd.DataFrame | None:
        if self.wells_ is None or other:
            return None
        return self.wells_[self.wells_["line"] == name]


def read_sections(
    data: Any, log: list[str], **reading: Any
) -> dict[str, Line]:
    """Return the points of each line, by its name."""
    if isinstance(data, Mapping):
        if not data:
            raise SurveyError("There is no line to read.")
        if reading.get("topography") is not None:
            raise ValidationError(
                "`topography` is for one line. With several, read "
                "each one with read_ert(file, topography=...)."
            )
        return {
            str(name): read_one(each, str(name), log, **reading)
            for name, each in data.items()
        }
    line = read_one(data, "", log, **reading)
    return {line.name or "line": line}


def join_lines(lines: dict[str, Line]) -> pd.DataFrame:
    """Return the points of all the lines in one table."""
    parts, kinds = [], []
    for name, line in lines.items():
        part = pd.DataFrame(
            {
                "line": name,
                "x": line.x,
                "depth": line.depth,
                "elevation": line.elevation,
                "resistivity": line.resistivity,
                **line.more,
            }
        )
        kinds.append(tuple(line.more))
        for values in line.more.values():
            part["normalized"] = np.abs(values) / line.resistivity
        parts.append(part)
    if len(set(kinds)) > 1:
        raise SurveyError(
            "All the lines must have the same properties. Some have "
            "a polarization, and others have none or another one."
        )
    return pd.concat(parts, ignore_index=True)


def _in_zone(table: pd.DataFrame, zone: pd.Series) -> pd.Series:
    return (
        table["found"]
        & table["x"].between(zone["x_from"], zone["x_to"])
        & table["depth"].between(zone["depth_from"], zone["depth_to"])
    )


def _near(features: NDArray, met: NDArray) -> NDArray:
    """Tell which points look like something that a well met."""
    return KDTree(met).query(features)[0] <= NEAR


def _check_limits(name: str, value: Any) -> tuple:
    try:
        low, high = value
        ends = [None if v is None else float(v) for v in (low, high)]
    except (TypeError, ValueError):
        ends = [-1.0]
    known = [v for v in ends if v is not None]
    if (
        not known
        or min(known) <= 0
        or not np.isfinite(known).all()
        or (len(known) == 2 and known[0] >= known[1])
    ):
        raise ValidationError(
            f"`{name}` must be the lowest and the highest value, "
            f"above 0, such as (None, 10), got {value!r}."
        )
    return tuple(ends)


def _describe(limits: Mapping[str, tuple]) -> str:
    texts = []
    for name, (low, high) in limits.items():
        unit = _UNITS[name]
        if low is None:
            texts.append(f"{name} below {high:g} {unit}")
        elif high is None:
            texts.append(f"{name} above {low:g} {unit}")
        else:
            texts.append(f"{name} from {low:g} to {high:g} {unit}")
    return " and ".join(texts)
