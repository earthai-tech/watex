"""Volume of a rock quarry, as a range."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from numbers import Real
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import numpy as np
import pandas as pd
from matplotlib.path import Path as Outline
from scipy.spatial.distance import cdist

from ..api.docs import SHARED_DOCS
from ..api.registry import Reference, register
from ..api.typing import ArrayLike, NDArray
from ..base import BaseSurveyModel
from ..compat.sklearn import (
    NOT_NEGATIVE,
    NUMBER,
    POSITIVE,
    SEED,
    Interval,
    StrOptions,
    check_params,
    whole_from,
)
from ..decorators import with_docs
from ..exceptions import SurveyError, ValidationError
from ..utils.validation import find_columns
from ._block import GroundBlock
from ._build import _read_places
from ._rock_top import (
    Holes,
    Reading,
    covariance,
    draw_tops,
    guess,
    is_strange,
    read_columns,
)
from ._rule import RULE

if TYPE_CHECKING:
    from matplotlib.axes import Axes

# 95, 50 and 5 chances in 100 to have at least this.
_CHANCES = {"P95": 5, "P50": 50, "P5": 95}
_STRANGE = 0.15
_FEW = 4
_CANDIDATES = 400


class _Site(NamedTuple):
    """What does not change when only the pit changes."""

    block: GroundBlock
    # The columns of the block that are known, and their places.
    known: NDArray
    place: NDArray
    reading: Reading
    middle: NDArray
    spread: NDArray
    holes: Holes | None
    permit: NDArray | None
    log: list[str]


@register(
    "interpretation.quarry",
    summary="Volume of a rock quarry, as a range",
    status="experimental",
    assumptions=(
        "The good rock is more resistive than the ground over it, "
        "and it continues down to the floor of the quarry."
    ),
    reference=Reference(
        authors=("Handcock, Mark S.", "Stein, Michael L."),
        year=1993,
        title="A Bayesian analysis of kriging",
        journal="Technometrics",
        volume="35",
        pages="403-410",
        doi="10.1080/00401706.1993.10485354",
    ),
)
@with_docs(SHARED_DOCS)
class QuarryEstimate(BaseSurveyModel):
    """Estimate the rock of a quarry, from its lines and boreholes.

    WATex finds the depth where the good rock begins, everywhere in
    the block, and corrects it with the boreholes. It then draws many
    possible surfaces of the rock that agree with both, and digs the
    same pit in each one. The volumes make a range, not one number.

    Parameters
    ----------
    floor : float, default=15.0
        Depth of the floor of the quarry under the ground (m).
    floor_elevation : float, optional
        Elevation of a flat floor (m). It replaces ``floor``.
    slope : float, default=60.0
        Angle of the sides of the pit with the horizontal (degrees).
        90 is a vertical side.
    setback : float, default=0.0
        Width of the strip that stays untouched inside the permit (m).
    density : float or tuple of float, optional
        Tonnes in one cubic metre of rock, or its lowest and highest
        value.
    waste : float or tuple of float, default=0.0
        Part of the rock that can not be sold, from 0 to 1, or its
        lowest and highest value: weathered zones, fractures, clay.
    n_random : int, default=400
        Number of possible surfaces of the rock.
    random_state : int, RandomState or None, default=0
        Seed of these surfaces.
    %(verbose)s

    Attributes
    ----------
    volume_low_, volume_, volume_high_ : float
        Rock that can be sold (m3), with 95, 50 and 5 chances in 100
        to have at least this.
    ratio_ : float
        Ground to take away for one cubic metre of this rock.
    ranges_ : DataFrame
        ``P95``, ``P50`` and ``P5`` of the ``volume`` (m3), of the
        ``tonnage`` (t) if ``density`` is given, and of the ``cover``:
        the ground to take away over the rock (m3).
    top_, top_low_, top_high_ : ndarray
        Depth of the good rock in each column of the block (m), and
        its 90 percent interval.
    pit_ : ndarray
        Depth of the pit in each column (m).
    boreholes_ : DataFrame or None
        The boreholes, with ``expected``: the depth that the sections
        gave before them (m).
    block_ : GroundBlock
        The block.
    fit_log_ : list of str
        What WATex decided, and what to check.

    See Also
    --------
    make_block : Join the lines into a block.
    TargetBodies : Bodies of any shape, such as ore.

    Notes
    -----
    The rule that turns a section into a depth was learned on
    simulated quarries. The range holds the doubt on the rule, on the
    ground between the lines and on the boreholes. It does not hold
    what nobody measured, such as a bad rock under the first metres of
    good one: give it in ``waste``, from cores.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import watex as wx
    >>> plan = wx.make_survey(n_electrodes=24, spacing=5)
    >>> mesh = wx.Mesh2D.from_survey(plan)
    >>> rock = mesh.box(depth=(6, np.inf))
    >>> line = wx.Ground2D(mesh, np.where(rock, 4000, 90)).simulate(
    ...     plan, random_state=0
    ... )
    >>> ert = wx.ERT().fit(line)
    >>> block = wx.make_block(
    ...     {
    ...         "P1": (ert, [(0, 0), (115, 0)]),
    ...         "P2": (ert, [(0, 50), (115, 50)]),
    ...     },
    ...     cell=5,
    ... )
    >>> holes = pd.DataFrame(
    ...     {
    ...         "easting": [20, 60, 95],
    ...         "northing": [0, 25, 50],
    ...         "top": [6.0, 6.0, 6.0],
    ...     }
    ... )
    >>> quarry = wx.QuarryEstimate(floor=14, slope=90, density=2.65)
    >>> quarry = quarry.fit(block, boreholes=holes)
    >>> list(quarry.ranges_)
    ['P95', 'P50', 'P5']
    >>> area = quarry.pit_.size * 25
    >>> bool(quarry.volume_low_ < 8 * area < quarry.volume_high_)
    True
    >>> deeper = quarry.dig(floor=16)
    >>> bool(deeper.volume_ > quarry.volume_)
    True
    """

    _kind = "Quarry"
    _results = {
        "volume_low": "m3",
        "volume": "m3",
        "volume_high": "m3",
        "ratio": "",
    }
    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "floor": POSITIVE,
        "floor_elevation": [*NUMBER, None],
        "slope": [Interval(Real, 20, 90, closed="both")],
        "setback": NOT_NEGATIVE,
        "density": "no_validation",
        "waste": "no_validation",
        "n_random": [whole_from(100)],
        "random_state": SEED,
    }

    def __init__(
        self,
        *,
        floor: float = 15.0,
        floor_elevation: float | None = None,
        slope: float = 60.0,
        setback: float = 0.0,
        density: float | tuple[float, float] | None = None,
        waste: float | tuple[float, float] = 0.0,
        n_random: int = 400,
        random_state: int | np.random.RandomState | None = 0,
        verbose: int | bool | None = None,
    ) -> None:
        self.floor = floor
        self.floor_elevation = floor_elevation
        self.slope = slope
        self.setback = setback
        self.density = density
        self.waste = waste
        self.n_random = n_random
        self.random_state = random_state
        self.verbose = verbose

    def fit(
        self,
        block: GroundBlock,
        *,
        boreholes: pd.DataFrame | None = None,
        permit: ArrayLike | pd.DataFrame | None = None,
    ) -> QuarryEstimate:
        """Estimate the quarry.

        Parameters
        ----------
        block : GroundBlock
            See :func:`~watex.make_block`.
        boreholes : DataFrame, optional
            ``easting``, ``northing`` and ``top``: the depth where the
            good rock begins (m). An empty ``top`` means that no good
            rock was met, down to the ``bottom`` of the borehole.
        permit : array-like or DataFrame, optional
            Corners (easting, northing) of the permit (m). By default,
            the whole block.

        Returns
        -------
        QuarryEstimate
            The fitted object.
        """
        if not isinstance(block, GroundBlock):
            raise ValidationError(
                "`block` must come from make_block. Got "
                f"{type(block).__name__}."
            )
        log = list(block.log)
        known, reading = read_columns(block)
        if known.sum() < 3:
            raise SurveyError(
                "The block is too small, or its lines do not go deep "
                "enough."
            )
        x, y = np.meshgrid(block.easting, block.northing)
        place = np.column_stack([x[known], y[known]])
        size = float(np.linalg.norm(np.ptp(place, axis=0)))
        middle = guess(reading, RULE)
        strange = is_strange(reading, RULE)
        if strange > _STRANGE:
            log.append(
                f"{strange:.0%} of the ground does not look like the "
                "quarries that taught the rule, so the range can be "
                "too narrow. Drill more boreholes."
            )
        self.boreholes_, holes = None, None
        if boreholes is not None:
            table, holes = _read_holes(block, known, boreholes)
            table["expected"] = np.exp(middle[holes.column])
            self.boreholes_ = table
        if holes is None or len(holes.column) < _FEW:
            log.append(
                "Four boreholes or more are needed for a decision. "
                "With fewer, the range is wide."
            )
        self._site = _Site(
            block,
            known,
            place,
            reading,
            middle,
            covariance(place, reading, RULE, size),
            holes,
            _read_permit(permit),
            log,
        )
        self.block_ = block
        self._tops = draw_tops(
            middle,
            self._site.spread,
            holes,
            self.n_random,
            self._random(),
        )
        low, median, high = np.percentile(
            self._tops, [5, 50, 95], axis=0
        )
        self.top_ = self._spread_out(median)
        self.top_low_ = self._spread_out(low)
        self.top_high_ = self._spread_out(high)
        return self._dig()

    def _random(self) -> np.random.Generator:
        seed = self.random_state
        if isinstance(seed, np.random.RandomState):
            seed = seed.randint(2**31)
        return np.random.default_rng(seed)

    def _spread_out(self, values: NDArray) -> NDArray:
        """Put the values of the known columns back on the map."""
        out = np.full(self._site.known.shape, np.nan)
        out[self._site.known] = values
        return out

    def _dig(self) -> QuarryEstimate:
        """Dig the pit in each possible ground."""
        site = self._site
        log = list(site.log)
        density, waste = self._materials()
        pit = self._shape(log)
        self.pit_ = self._spread_out(pit)
        area = site.block.cell[0] ** 2
        rock, cover = _measure(self._tops, pit, area)
        random = np.random.default_rng(1)
        sold = rock * (1 - random.uniform(*waste, len(rock)))
        self._volumes = sold
        rows = {"volume": sold, "cover": cover}
        if density is not None:
            rows["tonnage"] = sold * random.uniform(
                *density, len(sold)
            )
        self.ranges_ = pd.DataFrame(
            {
                name: {k: np.percentile(v, q) for k, v in rows.items()}
                for name, q in _CHANCES.items()
            }
        )
        self.volume_low_, self.volume_, self.volume_high_ = (
            float(self.ranges_.loc["volume", name])
            for name in _CHANCES
        )
        some = sold > 0
        self.ratio_ = (
            float(np.median(cover[some] / sold[some]))
            if some.any()
            else np.nan
        )
        if self.volume_ == 0:
            log.append(
                "The pit does not reach the good rock. Try a deeper "
                "floor."
            )
        deepest = float(site.block.depth[-1])
        if pit.max() > deepest:
            log.append(
                f"The pit goes down to {pit.max():.0f} m, but the "
                f"lines stop at {deepest:.0f} m. Below, the rock is "
                "supposed good. Check it with a borehole."
            )
        return self._finish(log)

    def _materials(self) -> tuple[Any, tuple[float, float]]:
        density = None
        if self.density is not None:
            density = _pair("density", self.density, 0.5, 8)
        return density, _pair("waste", self.waste, 0, 1)

    def _find_floor(self) -> NDArray:
        """Return the depth of the floor in each known column."""
        site = self._site
        ground = site.block.elevation[site.known]
        if self.floor_elevation is None:
            return np.full(len(ground), float(self.floor))
        depth = np.maximum(ground - self.floor_elevation, 0)
        if not depth.any():
            raise ValidationError(
                f"floor_elevation={self.floor_elevation:g} is over "
                f"the ground, which goes from {ground.min():.0f} to "
                f"{ground.max():.0f} m."
            )
        return depth

    def _shape(self, log: list[str]) -> NDArray:
        """Return the depth of the pit in each known column."""
        site = self._site
        depth = self._find_floor()
        away, missing = _find_edge(site)
        if not (away > 0).any():
            raise SurveyError(
                "The permit is outside of the block. Check the "
                "coordinates."
            )
        if missing > 0.05:
            log.append(
                f"The lines do not cover {missing:.0%} of the permit. "
                "This part is not in the volume."
            )
        room = np.maximum(away - self.setback, 0)
        if self.slope < 90:
            depth = np.minimum(
                depth, room * np.tan(np.radians(self.slope))
            )
        return np.where(room > 0, depth, 0)

    def dig(self, **changes: Any) -> QuarryEstimate:
        """Dig another pit in the same ground.

        The surfaces of the rock are kept, so the answer comes at
        once, and two pits can be compared.

        Parameters
        ----------
        **changes
            New values of ``floor``, ``floor_elevation``, ``slope``,
            ``setback``, ``density`` or ``waste``.

        Returns
        -------
        QuarryEstimate
            Another fitted object. This one does not change.
        """
        self._check_fitted()
        free = {
            *("floor", "floor_elevation", "slope"),
            *("setback", "density", "waste"),
        }
        wrong = sorted(set(changes) - free)
        if wrong:
            raise ValidationError(
                f"`dig` can not change {wrong[0]!r}. It accepts: "
                f"{', '.join(sorted(free))}."
            )
        if "floor" in changes:
            changes.setdefault("floor_elevation", None)
        out = copy.copy(self)
        for name, value in changes.items():
            setattr(out, name, value)
        rules = self._parameter_constraints
        check_params(
            {
                n: rules[n]
                for n in changes
                if rules[n] != "no_validation"
            },
            {
                n: v
                for n, v in changes.items()
                if rules[n] != "no_validation"
            },
        )
        return out._dig()

    def plan_boreholes(
        self,
        count: int = 4,
        *,
        avoid: Sequence[ArrayLike | pd.DataFrame] = (),
    ) -> pd.DataFrame:
        """Show what the boreholes bring, and where to drill next.

        It needs no borehole to begin with. The first place is the one
        whose depth of rock tells most about the volume. The next one
        tells most about what is left to know, and so on.

        Parameters
        ----------
        count : int, default=4
            Number of new boreholes to propose, one after the other.
        avoid : sequence of array-like or DataFrame, optional
            Zones where nobody can drill, such as a house, a road or a
            river. Each one has the (easting, northing) of its corners
            (m).

        Returns
        -------
        DataFrame
            One row for each number of ``boreholes``, from none:
            ``volume_low`` and ``volume_high`` (m3), and the ``range``:
            half of their distance, as a part of the volume.
            ``planned`` is False for the boreholes that were drilled,
            in the order of the table. The new ones have a place,
            ``easting`` and ``northing`` (m), the range that is
            expected after them, and their ``length``: the depth of
            the floor there (m). ``top_low`` and ``top_high`` say
            between which depths they should meet the good rock (m).
        """
        self._check_fitted()
        check_params({"count": [whole_from(0, 20)]}, {"count": count})
        free = self._find_free(avoid) if count else np.array([])
        rows = [*self._past(), *self._next(count, free)]
        names = ["boreholes", "easting", "northing"]
        names += ["volume_low", "volume_high", "range", "planned"]
        table = pd.DataFrame(rows, columns=names)
        site = self._site
        depth = self._find_floor()
        for name in ("length", "top_low", "top_high"):
            table[name] = np.nan
        for i in table.index[table["planned"]]:
            place = table.loc[i, ["easting", "northing"]]
            gap = site.place - place.to_numpy(float)
            at = int(np.argmin((gap**2).sum(axis=1)))
            table.loc[i, ["length", "top_low", "top_high"]] = (
                depth[at],
                *np.percentile(self._tops[:, at], [5, 95]),
            )
        return table

    def _find_free(self, avoid: Any) -> NDArray:
        """Return the columns of the pit where one can drill."""
        site = self._site
        free = self.pit_[site.known] > 0
        for zone in avoid:
            corners = _read_places("avoid", zone)
            if len(corners) < 3:
                raise ValidationError(
                    "Each zone of `avoid` needs three corners or more."
                )
            around = Outline(np.vstack([corners, corners[:1]]))
            free &= ~around.contains_points(site.place)
        if not free.any():
            raise ValidationError(
                "`avoid` leaves no place to drill in the pit."
            )
        return np.flatnonzero(free)

    def _past(self) -> list[tuple[Any, ...]]:
        site = self._site
        drilled = 0 if site.holes is None else len(site.holes.column)
        area = site.block.cell[0] ** 2
        pit = self.pit_[site.known]
        _, waste = self._materials()
        rows = []
        for n in range(drilled + 1):
            volumes = self._volumes
            place = (np.nan, np.nan)
            if n < drilled:
                part = Holes(*(v[:n] for v in site.holes))
                tops = draw_tops(
                    site.middle,
                    site.spread,
                    part,
                    self.n_random,
                    self._random(),
                )
                volumes, _ = _measure(tops, pit, area)
                volumes = volumes * (1 - np.mean(waste))
            if n:
                place = tuple(site.place[site.holes.column[n - 1]])
            low, high = np.percentile(volumes, [5, 95])
            rows.append((n, *place, low, high, self._part(low, high)))
        return [(*row, False) for row in rows]

    def _part(self, low: float, high: float) -> float:
        if self.volume_ == 0:
            return np.nan
        return (high - low) / 2 / self.volume_

    def _next(
        self, count: int, inside: NDArray
    ) -> list[tuple[Any, ...]]:
        """Choose the boreholes that explain the volume best."""
        site = self._site
        step = max(len(inside) // _CANDIDATES, 1)
        inside = inside[::step]
        if not count:
            return []
        tops = np.log(self._tops[:, inside])
        tops = tops - tops.mean(axis=0)
        left = self._volumes - self._volumes.mean()
        total = left.std()
        first = 0 if site.holes is None else len(site.holes.column)
        rows = []
        for i in range(1, count + 1):
            size = np.sqrt((tops**2).sum(axis=0) + 1e-12)
            gain = np.abs(left @ tops) / size
            best = int(np.argmax(gain))
            known = tops[:, best] / size[best]
            left = left - known * (known @ left)
            tops = tops - np.outer(known, known @ tops)
            shrink = left.std() / total if total else 0.0
            low, high = (
                self.volume_ + shrink * (v - self.volume_)
                for v in (self.volume_low_, self.volume_high_)
            )
            rows.append(
                (
                    first + i,
                    *site.place[inside[best]],
                    *(low, high, self._part(low, high)),
                    True,
                )
            )
        return rows

    def _find_top(self, surface: str) -> NDArray:
        """Return the rock of a low, middle or high volume."""
        aim = {
            "low": self.volume_low_,
            "middle": self.volume_,
            "high": self.volume_high_,
        }[surface]
        # The mean of several surfaces is smooth, as a real one.
        near = np.argsort(np.abs(self._volumes - aim))
        some = self._tops[near[: max(len(near) // 20, 1)]]
        return self._spread_out(np.exp(np.log(some).mean(axis=0)))

    def plot(
        self,
        kind: str = "map",
        ax: Axes | None = None,
        *,
        surface: str = "middle",
        holes: pd.DataFrame | None = None,
        height: float | None = None,
        view: tuple[float, float] = (34, -60),
    ) -> Axes:
        """Draw the quarry.

        Parameters
        ----------
        kind : {"map", "range", "rock", "pit"}, default="map"
            The depth of the good rock with the pit and the boreholes;
            the range of the volume against the number of boreholes;
            or the ground in 3D, with the rock of the pit or with the
            pit already dug.
        ax : matplotlib Axes, optional
            Axes to draw on. New ones are created by default. ``rock``
            and ``pit`` need axes in three dimensions.
        surface : {"middle", "low", "high"}, default="middle"
            The rock of ``rock`` and ``pit``: one with the middle, the
            low or the high volume. The places where they differ are
            those where the doubt is.
        holes : DataFrame, optional
            Boreholes to propose, from :meth:`plan_boreholes`, drawn
            in the map, ``rock`` and ``pit``.
        height : float, optional
            How many times larger the heights are drawn, in 3D.
        view : tuple of float, default=(34, -60)
            Height and direction of your eyes, in 3D (degrees).

        Returns
        -------
        matplotlib Axes
        """
        from ._draw_quarry import draw_map, draw_range
        from ._draw_quarry3d import draw_quarry

        self._check_fitted()
        check_params(
            {
                "kind": [StrOptions(["map", "range", "rock", "pit"])],
                "surface": [StrOptions(["low", "middle", "high"])],
                "height": [*POSITIVE, None],
            },
            {"kind": kind, "surface": surface, "height": height},
        )
        if holes is not None:
            holes = holes[holes["planned"]]
        if kind == "range":
            return draw_range(self, ax)
        if kind == "map":
            return draw_map(self, ax, holes)
        return draw_quarry(
            self, ax, kind, surface, holes, height, view
        )


def _measure(
    tops: NDArray, pit: NDArray, area: float
) -> tuple[NDArray, NDArray]:
    """Return the rock and the cover of each possible ground."""
    rock = np.maximum(pit - tops, 0)
    cover = np.where(rock > 0, tops, 0)
    return rock.sum(axis=1) * area, cover.sum(axis=1) * area


def _pair(
    name: str, given: Any, least: float, most: float
) -> tuple[float, float]:
    try:
        low, high = given if np.ndim(given) else (given, given)
        low, high = float(low), float(high)
    except (TypeError, ValueError):
        raise ValidationError(
            f"`{name}` must be a number, or its lowest and highest "
            f"value. Got {given!r}."
        ) from None
    if not least <= low <= high <= most:
        raise ValidationError(
            f"`{name}` must be between {least:g} and {most:g}, the "
            f"lowest value first. Got {given!r}."
        )
    return low, high


def _read_holes(
    block: GroundBlock, known: NDArray, boreholes: pd.DataFrame
) -> tuple[pd.DataFrame, Holes]:
    found, _ = find_columns(boreholes, ["easting", "northing"], [])
    if "top" not in boreholes:
        raise ValidationError(
            "`boreholes` needs a column 'top': the depth where the "
            "good rock begins (m)."
        )
    table = boreholes.reset_index(drop=True).copy()
    top = table["top"].to_numpy(float)
    bottom = np.full(len(table), np.nan)
    if "bottom" in table:
        bottom = table["bottom"].to_numpy(float)
    unmet = np.isnan(top)
    if (unmet & ~(bottom > 0)).any():
        raise ValidationError(
            "A borehole without 'top' needs its 'bottom': the depth "
            "where it stopped (m)."
        )
    number = np.full(known.shape, -1)
    number[known] = np.arange(known.sum())
    column = []
    for x, y in table[[found["easting"], found["northing"]]].to_numpy(
        float
    ):
        i = int(np.argmin(np.abs(block.northing - y)))
        j = int(np.argmin(np.abs(block.easting - x)))
        away = max(
            abs(block.northing[i] - y), abs(block.easting[j] - x)
        )
        if away > block.cell[0] or number[i, j] < 0:
            raise SurveyError(
                f"The borehole at ({x:g}, {y:g}) is outside of the "
                "block."
            )
        column.append(number[i, j])
    # Rock at the surface has no logarithm.
    least = block.depth[0] / 2
    return table, Holes(
        np.array(column, dtype=int),
        np.where(unmet, np.nan, np.maximum(top, least)),
        bottom,
    )


def _read_permit(permit: Any) -> NDArray | None:
    if permit is None:
        return None
    corners = _read_places("permit", permit)
    if len(corners) < 3:
        raise ValidationError("`permit` needs three corners or more.")
    return corners


def _find_edge(site: _Site) -> tuple[NDArray, float]:
    """Return the distance to the edge, positive inside.

    The second value is the part of the permit without measurements.
    """
    side = site.block.cell[0]
    if site.permit is None:
        known = np.pad(site.known, 1)
        x = site.block.easting[0] - side
        y = site.block.northing[0] - side
        i, j = np.nonzero(~known)
        outside = np.column_stack([x + side * j, y + side * i])
        away = cdist(site.place, outside).min(axis=1)
        return away - side / 2, 0.0
    corners = site.permit
    around = Outline(np.vstack([corners, corners[:1]]))
    inside = around.contains_points(site.place)
    away = np.full(len(site.place), np.inf)
    for one, two in zip(
        corners, np.roll(corners, -1, axis=0), strict=True
    ):
        long = two - one
        part = (site.place - one) @ long / max(long @ long, 1e-12)
        near = one + np.clip(part, 0, 1)[:, None] * long
        away = np.minimum(
            away, np.linalg.norm(site.place - near, axis=1)
        )
    x, y = corners.T
    area = abs(x @ np.roll(y, 1) - y @ np.roll(x, 1)) / 2
    missing = 1 - inside.sum() * side**2 / max(area, 1e-9)
    return np.where(inside, away, 0), max(float(missing), 0.0)
