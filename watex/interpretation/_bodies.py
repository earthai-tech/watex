from __future__ import annotations

from numbers import Real
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import numpy as np
import pandas as pd
from scipy import ndimage

from ..api.docs import SHARED_DOCS
from ..api.registry import register
from ..api.typing import NDArray
from ..base import BaseSurveyModel
from ..compat.sklearn import (
    POSITIVE,
    SEED,
    Interval,
    check_params,
    whole_from,
)
from ..decorators import with_docs
from ..exceptions import ValidationError
from ..utils.validation import find_columns
from ._block import GroundBlock

if TYPE_CHECKING:
    from mpl_toolkits.mplot3d import Axes3D

# A cell with less than this chance can not belong to a body.
_LEAST = 0.1
# Under this part of measured cells, a body is mostly a guess.
_GUESS = 0.5
_COLUMNS = [
    *("volume", "volume_low", "volume_high", "tonnage"),
    *("top", "bottom", "thickness", "area", "cover", "chance"),
    *("easting", "northing", "measured"),
]


class _Tried(NamedTuple):
    """What the boreholes say about the limit of the resistivity."""

    limits: NDArray
    weights: NDArray
    # Usual error of the depths in the block (m).
    gap: float
    # The target never begins at the surface.
    soil: bool


@register(
    "interpretation.bodies",
    summary="Bodies of rock, water or ore in a block of the ground",
    status="experimental",
    assumptions=(
        "The target differs from the ground around it by its "
        "resistivity or its chargeability, and your limits are right "
        "for the site. The errors of the two properties are "
        "independent."
    ),
)
@with_docs(SHARED_DOCS)
class TargetBodies(BaseSurveyModel):
    """Find the bodies of a target, their volume and where to drill.

    You say what the target is with limits: fresh rock is resistive,
    a fractured aquifer is less resistive than the rock around it, and
    many sulfide ores are conductive and polarizable. The limits come
    from the site, not from a book. A section makes every limit
    gradual, so a body can look two or three times smaller than it is.
    With the ``boreholes`` that reached the target, ``fit`` corrects
    the limit of the resistivity. For the rock of a quarry, use
    :class:`~watex.QuarryEstimate`.

    Parameters
    ----------
    resistivity : tuple of float, optional
        Lowest and highest resistivity of the target (ohm.m). ``None``
        is no limit: ``(1000, None)``.
    chargeability : tuple of float, optional
        Lowest and highest chargeability (mV/V).
    depth : tuple of float, optional
        Depths where the target is useful (m), such as ``(0, 20)`` for
        a quarry.
    min_chance : float, default=0.5
        A cell belongs to a body if its chance is at least this.
    min_volume : float, optional
        Smallest body to keep (m3). By default, 20 cells.
    density : float, optional
        Tonnes in one cubic metre, to get a tonnage.
    limit_factor : float, default=1.5
        How far your limits can be from the right ones, as a factor.
        The interval of the volumes holds this doubt. 1 trusts them.
        A limit that the boreholes corrected does not need it.
    n_random : int, default=100
        Number of possible blocks that give the range of the volumes.
    random_state : int, RandomState or None, default=0
        Seed of these blocks.
    %(verbose)s

    Attributes
    ----------
    n_bodies_ : int
        Number of bodies.
    volume_, volume_low_, volume_high_ : float
        Volume of all the bodies (m3), and its 90 percent interval.
    easting_, northing_ : float
        The best place to drill (m), ``nan`` without a body.
    limits_ : dict
        The limits that were used, after the boreholes.
    boreholes_ : DataFrame or None
        The boreholes, with ``found``: the top of the target in the
        block (m).
    bodies_ : DataFrame
        One row for each body, the largest first: ``volume`` and its
        interval (m3), ``tonnage`` (t), depths of the ``top`` and the
        ``bottom`` (m), largest ``thickness`` (m), ``area`` on the map
        (m2), ``cover``: the ground to take away over it (m3), its
        mean ``chance``, its center, and ``measured``: the part of it
        that the measurements reach. A body can be false when most of
        it is under the ends of the lines.
    sites_ : DataFrame
        The best place to drill in each body: ``easting``,
        ``northing``, ``top`` and ``bottom`` (m), ``metres``: the
        length of target to expect, its ``chance``, and the
        ``distance`` to the nearest measurement (m).
    chance_ : ndarray
        Chance of the target in each cell of the block.
    label_ : ndarray
        Number of the body of each cell, from 1. 0 is no body.
    fit_log_ : list of str
        What WATex decided, and what to check.

    See Also
    --------
    make_block : Join the lines into a block.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import watex as wx
    >>> plan = wx.make_survey(n_electrodes=16, spacing=5)
    >>> mesh = wx.Mesh2D.from_survey(plan)
    >>> rock = mesh.box(depth=(6, np.inf))
    >>> line = wx.Ground2D(mesh, np.where(rock, 900, 90)).simulate(
    ...     plan, random_state=0
    ... )
    >>> ert = wx.ERT().fit(line)
    >>> block = wx.make_block(
    ...     {
    ...         "P1": (ert, [(0, 0), (75, 0)]),
    ...         "P2": (ert, [(0, 50), (75, 50)]),
    ...     },
    ...     cell=5,
    ... )
    >>> hole = pd.DataFrame(
    ...     {"easting": [40], "northing": [0], "top": [6]}
    ... )
    >>> rock = wx.TargetBodies(resistivity=(400, None))
    >>> rock = rock.fit(block, boreholes=hole)
    >>> rock.n_bodies_
    1
    >>> bool(4 < rock.bodies_["top"][1] < 8)
    True
    """

    _kind = "Bodies in a block"
    _results = {
        "n_bodies": "",
        "volume": "m3",
        "volume_low": "m3",
        "volume_high": "m3",
        "easting": "m",
        "northing": "m",
    }
    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "resistivity": "no_validation",
        "chargeability": "no_validation",
        "depth": "no_validation",
        "min_chance": [Interval(Real, _LEAST, 1, closed="both")],
        "min_volume": [*POSITIVE, None],
        "density": [*POSITIVE, None],
        "limit_factor": [Interval(Real, 1, 10, closed="both")],
        "n_random": [whole_from(20)],
        "random_state": SEED,
    }

    def __init__(
        self,
        *,
        resistivity: tuple[float | None, float | None] | None = None,
        chargeability: tuple[float | None, float | None] | None = None,
        depth: tuple[float | None, float | None] | None = None,
        min_chance: float = 0.5,
        min_volume: float | None = None,
        density: float | None = None,
        limit_factor: float = 1.5,
        n_random: int = 100,
        random_state: int | np.random.RandomState | None = 0,
        verbose: int | bool | None = None,
    ) -> None:
        self.resistivity = resistivity
        self.chargeability = chargeability
        self.depth = depth
        self.min_chance = min_chance
        self.min_volume = min_volume
        self.density = density
        self.limit_factor = limit_factor
        self.n_random = n_random
        self.random_state = random_state
        self.verbose = verbose

    def fit(
        self,
        block: GroundBlock,
        *,
        boreholes: pd.DataFrame | None = None,
    ) -> TargetBodies:
        """Find the bodies.

        Parameters
        ----------
        block : GroundBlock
            See :func:`~watex.make_block`.
        boreholes : DataFrame, optional
            Boreholes that say where the target begins: ``easting``,
            ``northing`` and ``top`` (m). An empty ``top`` means that
            the target was not met, down to the ``bottom`` of the
            borehole. The limit of the resistivity is changed to
            agree with them. Give only one limit then.

        Returns
        -------
        TargetBodies
            The fitted object.
        """
        if not isinstance(block, GroundBlock):
            raise ValidationError(
                "`block` must come from make_block. Got "
                f"{type(block).__name__}."
            )
        rules = {
            name: _limits(name, getattr(self, name))
            for name in ("resistivity", "chargeability")
            if getattr(self, name) is not None
        }
        if not rules:
            raise ValidationError(
                "Say what the target is, with `resistivity` or "
                "`chargeability`: resistivity=(1000, None)."
            )
        log = list(block.log)
        tried = None
        self.boreholes_ = None
        if boreholes is not None:
            tried = self._correct(block, rules, boreholes, log)
        elif "resistivity" in rules:
            log.append(
                "The limits were used as you gave them. A section "
                "makes limits gradual, so the volume can be far from "
                "the true one. The interval supposes that they are "
                f"right within a factor {self.limit_factor:g}. "
                "Correct them with `boreholes` in `fit`."
            )
        self.limits_ = dict(rules)
        chance = _join(block, rules)
        if tried is not None and tried.soil:
            chance[_find_soil(block, rules["resistivity"])] = 0
        useful = np.ones(len(block.depth), dtype=bool)
        if self.depth is not None:
            low, high = _limits("depth", self.depth)
            useful = (block.depth >= low) & (block.depth <= high)
            chance[~useful] = np.where(
                np.isfinite(chance[~useful]), 0, np.nan
            )
        self.chance_ = chance
        self.label_ = self._separate(block, chance)
        self.n_bodies_ = int(self.label_.max())
        volumes = self._vary(block, rules, useful, tried)
        self.bodies_ = self._measure(block, volumes)
        self.sites_ = self._choose(block)
        total = volumes.sum(axis=1)
        low, high = np.percentile(total, [5, 95])
        self.volume_ = float(self.bodies_["volume"].sum())
        self.volume_low_ = min(float(low), self.volume_)
        self.volume_high_ = max(float(high), self.volume_)
        first = {"easting": np.nan, "northing": np.nan}
        if self.n_bodies_:
            # A body that is mostly a guess is not the first to drill.
            sure = self.bodies_["measured"] >= _GUESS
            first = self.sites_.loc[sure.idxmax() if sure.any() else 1]
        self.easting_ = float(first["easting"])
        self.northing_ = float(first["northing"])
        self.block_ = block
        self._explain(log, block)
        return self._finish(log)

    def _correct(
        self,
        block: GroundBlock,
        rules: dict[str, tuple[float, float]],
        boreholes: pd.DataFrame,
        log: list[str],
    ) -> _Tried:
        """Find the limit that agrees best with the boreholes."""
        if "resistivity" not in rules:
            raise ValidationError(
                "`boreholes` correct the limit of the resistivity. "
                "Give `resistivity` too."
            )
        low, high = rules["resistivity"]
        above = np.isinf(high)
        if not above and low > 0:
            raise ValidationError(
                "`boreholes` correct one limit of the resistivity. "
                "Give only one, such as (1000, None)."
            )
        found, _ = find_columns(boreholes, ["easting", "northing"], [])
        if "top" not in boreholes:
            raise ValidationError(
                "`boreholes` needs a column 'top': the depth where "
                "the target begins (m)."
            )
        table = boreholes.reset_index(drop=True).copy()
        height = block.cell[1]
        last = float(block.depth[-1] + height / 2)
        places = table[[found["easting"], found["northing"]]]
        columns = [
            np.log(block.at(x, y)["resistivity"].to_numpy())
            for x, y in places.to_numpy(float)
        ]
        top = table["top"].to_numpy(float)
        reach = np.full(len(table), last)
        if "bottom" in table:
            # Under the block, nothing can be compared.
            bottom = table["bottom"].to_numpy(float)
            reach = np.fmin(reach, bottom)
        seen = np.where(np.isnan(top), reach, np.minimum(top, reach))
        start = 0.0
        if self.depth is not None:
            start = max(_limits("depth", self.depth)[0], 0.0)
        seen = np.maximum(seen, start)
        # No borehole met the target at the surface, so what is alike
        # there, such as laterite over granite, is something else.
        soil = bool(seen.min() > start + height)
        every = np.log(block.values["resistivity"])
        tried = np.linspace(*np.nanpercentile(every, [1, 99]), 80)
        tops = np.array(
            [
                [
                    _first(
                        *(block.depth, rho, limit, above),
                        *((start, last), soil),
                    )
                    for rho in columns
                ]
                for limit in tried
            ]
        )
        gap = np.minimum(tops, reach) - seen
        size = np.mean(gap**2, axis=1)
        best = int(np.argmin(size))
        limit = float(np.exp(tried[best]))
        doubt = size[best] + height**2
        weight = np.exp(-len(table) * (size - size[best]) / 2 / doubt)
        table["found"] = np.where(
            tops[best] < last, tops[best], np.nan
        )
        self.boreholes_ = table
        rules["resistivity"] = (
            (limit, np.inf) if above else (-np.inf, limit)
        )
        log.append(
            f"With {len(table)} borehole(s), the limit of the "
            f"resistivity is {limit:.0f} ohm.m instead of "
            f"{low if above else high:g}. The tops then differ by "
            f"{np.sqrt(size[best]):.1f} m."
        )
        if len(table) < 3:
            log.append(
                "Three boreholes or more are better, some of them "
                "without the target."
            )
        if soil and _find_soil(block, rules["resistivity"]).any():
            log.append(
                "The ground at the surface is like the target in "
                "some places, but no borehole met the target there. "
                "It was left out."
            )
        return _Tried(
            np.exp(tried),
            weight / weight.sum(),
            float(np.sqrt(doubt)),
            soil,
        )

    def _separate(
        self, block: GroundBlock, chance: NDArray
    ) -> NDArray:
        """Number the bodies, the largest first."""
        inside = np.nan_to_num(chance) >= self.min_chance
        label, count = ndimage.label(inside)
        size = np.bincount(label.ravel(), minlength=count + 1)[1:]
        least = (
            20
            if self.min_volume is None
            else self.min_volume / block.cell_volume
        )
        order = [i for i in np.argsort(-size) if size[i] >= least]
        number = np.zeros(count + 1, dtype=int)
        number[[i + 1 for i in order]] = np.arange(1, len(order) + 1)
        return number[label]

    def _vary(
        self,
        block: GroundBlock,
        rules: dict[str, tuple[float, float]],
        useful: NDArray,
        tried: _Tried | None,
    ) -> NDArray:
        """Return the volume of each body in many possible blocks."""
        n = self.n_bodies_
        if n == 0:
            return np.zeros((self.n_random, 1))
        # A place that is near two bodies counts for the nearest.
        nearest = ndimage.distance_transform_edt(
            self.label_ == 0,
            return_distances=False,
            return_indices=True,
        )
        zone = self.label_[tuple(nearest)]
        factor = self.limit_factor
        free = {
            name: (low / factor, high * factor)
            for name, (low, high) in rules.items()
            if tried is None or name != "resistivity"
        }
        widest = _join(block, {**rules, **free})
        soil = np.zeros(block.shape, dtype=bool)
        if tried is not None and tried.soil:
            soil = _find_soil(block, rules["resistivity"])
        zone[~(np.nan_to_num(widest) >= _LEAST) | soil] = 0
        seed = self.random_state
        if isinstance(seed, np.random.RandomState):
            seed = seed.randint(2**31)
        random = np.random.default_rng(seed)
        found = None
        for name, (low, high) in rules.items():
            values = block.simulate(name, self.n_random, random)
            if name == "resistivity" and tried is not None:
                # The boreholes leave a doubt on the limit, and show
                # how far the depths of the sections are wrong.
                values = _move(
                    values,
                    random.normal(0, tried.gap, self.n_random)
                    / block.cell[1],
                )
                some = random.choice(
                    tried.limits, self.n_random, p=tried.weights
                )[:, None, None, None]
                low, high = (
                    (some, high) if np.isinf(high) else (low, some)
                )
            elif factor > 1:
                turn = random.uniform(-1, 1, self.n_random)
                turn = factor ** turn[:, None, None, None]
                low, high = low * turn, high * turn
            with np.errstate(invalid="ignore"):
                good = (values >= low) & (values <= high)
            found = good if found is None else found & good
        found[:, ~useful] = False
        return (
            np.array(
                [
                    np.bincount(zone[one], minlength=n + 1)[1:]
                    for one in found
                ]
            )
            * block.cell_volume
        )

    def _measure(
        self, block: GroundBlock, volumes: NDArray
    ) -> pd.DataFrame:
        side, height = block.cell
        covered = block.covered()
        rows = []
        for i in range(1, self.n_bodies_ + 1):
            inside = self.label_ == i
            layers = np.flatnonzero(inside.any(axis=(1, 2)))
            columns = inside.any(axis=0)
            top = np.argmax(inside, axis=0)[columns] * height
            volume = inside.sum() * block.cell_volume
            _, north, east = np.nonzero(inside)
            low, high = np.percentile(volumes[:, i - 1], [5, 95])
            low, high = min(low, volume), max(high, volume)
            rows.append(
                (
                    *(volume, low, high),
                    volume * self.density if self.density else np.nan,
                    layers[0] * height,
                    (layers[-1] + 1) * height,
                    inside.sum(axis=0).max() * height,
                    columns.sum() * side**2,
                    top.sum() * side**2,
                    self.chance_[inside].mean(),
                    block.easting[east].mean(),
                    block.northing[north].mean(),
                    covered[inside].mean(),
                )
            )
        out = pd.DataFrame(rows, columns=_COLUMNS, dtype=float)
        out.index = pd.RangeIndex(1, len(out) + 1, name="body")
        return out if self.density else out.drop(columns="tonnage")

    def _choose(self, block: GroundBlock) -> pd.DataFrame:
        height = block.cell[1]
        rows = []
        for i in range(1, self.n_bodies_ + 1):
            inside = self.label_ == i
            metres = np.where(inside, self.chance_, 0).sum(axis=0)
            north, east = np.unravel_index(
                np.argmax(metres), metres.shape
            )
            layers = np.flatnonzero(inside[:, north, east])
            rows.append(
                (
                    block.easting[east],
                    block.northing[north],
                    layers[0] * height,
                    (layers[-1] + 1) * height,
                    metres[north, east] * height,
                    self.chance_[layers, north, east].mean(),
                    block.distance[north, east],
                )
            )
        names = ["easting", "northing", "top", "bottom", "metres"]
        out = pd.DataFrame(
            rows, columns=[*names, "chance", "distance"], dtype=float
        )
        out.index = pd.RangeIndex(1, len(out) + 1, name="body")
        return out

    def _explain(self, log: list[str], block: GroundBlock) -> None:
        if not self.n_bodies_:
            best = np.nanmax(self.chance_)
            log.append(
                f"No body was found. The best cell has a chance of "
                f"{best:.2f}. Check the limits of the target."
            )
            return
        part = self.bodies_["measured"]
        for i, some in part[part < _GUESS].items():
            log.append(
                f"Body {i}: the measurements reach only {some:.0%} of "
                "it. The rest is a guess, and the body can be false. "
                "Measure there before you drill."
            )
        last = self.label_[-1]
        numbers = np.unique(last[last > 0])
        if len(numbers):
            log.append(
                "Body "
                + ", ".join(map(str, numbers))
                + " goes down to the bottom of the block, so it can "
                "be larger than its volume says."
            )
        edge = ndimage.binary_erosion(np.isfinite(block.distance))
        outer = np.unique(self.label_[:, ~edge])
        outer = outer[outer > 0]
        if len(outer):
            log.append(
                "Body "
                + ", ".join(map(str, outer))
                + " reaches the side of the block and can continue "
                "outside."
            )

    def plan_holes(self, dip: float = 60.0) -> pd.DataFrame:
        """Propose an inclined borehole through each body.

        A long body, such as a mineral vein, is crossed at a right
        angle to its length, from the side where it goes down. A body
        that is round on the map gets a vertical borehole. The slope
        in a volume is less sure than its place: check it with the
        first borehole, then plan the others.

        Parameters
        ----------
        dip : float, default=60
            Angle between the borehole and the horizontal, from 30 to
            90 degrees.

        Returns
        -------
        DataFrame
            One row for each body: ``easting``, ``northing`` and
            ``elevation`` of the start (m); ``azimuth``, clockwise
            from the north, and ``dip`` (degrees); ``length`` (m);
            ``enter`` and ``leave``, where the body is along the
            borehole (m); the ``metres`` of target to expect, and
            their ``chance``; ``slope``: metres to the side for each
            metre down. Under about 0.1, the body is nearly vertical
            or its side is not sure: drill a first borehole before
            you choose the side of the others.
        """
        from ._holes import plan_holes

        self._check_fitted()
        check_params(
            {"dip": [Interval(Real, 30, 90, closed="both")]},
            {"dip": dip},
        )
        return plan_holes(self, float(dip))

    def plot(
        self,
        ax: Axes3D | None = None,
        *,
        fence: bool = True,
        holes: pd.DataFrame | None = None,
        height: float | None = None,
        view: tuple[float, float] = (28, -60),
    ) -> Axes3D:
        """Draw the bodies in the ground, and the places to drill.

        Parameters
        ----------
        ax : matplotlib Axes3D, optional
            Axes to draw on. New ones are created by default.
        fence : bool, default=True
            Draw the lines on the ground, with their sections.
        holes : DataFrame, optional
            Boreholes from :meth:`plan_holes`, to draw instead of the
            vertical ones.
        height : float, optional
            How many times the heights are larger than the distances.
        view : tuple of float, default=(28, -60)
            Angles of the eye: over the ground, and around it.

        Returns
        -------
        matplotlib Axes3D
        """
        from ._draw import draw_bodies

        self._check_fitted()
        return draw_bodies(self, ax, fence, height, view, holes)


def _join(
    block: GroundBlock, rules: dict[str, tuple[float, float]]
) -> NDArray:
    """Return the chance that a cell follows all the rules."""
    chance = np.ones(block.shape)
    for name, (low, high) in rules.items():
        chance = chance * block.chance(name, low, high)
    return chance


def _find_soil(
    block: GroundBlock, rule: tuple[float, float]
) -> NDArray:
    """Return what is like the target from the surface, and ends."""
    rho = block.values["resistivity"]
    with np.errstate(invalid="ignore"):
        inside = (rho >= rule[0]) & (rho <= rule[1])
    run = np.logical_and.accumulate(inside, axis=0)
    # The target itself can come up to the surface: it does not end.
    ends = (np.isfinite(rho) & ~inside).any(axis=0)
    return run & ends


def _move(values: NDArray, layers: NDArray) -> NDArray:
    """Move each realization down by a number of layers."""
    out = np.empty_like(values)
    last = values.shape[1] - 1
    for i, down in enumerate(layers):
        place = np.clip(np.arange(last + 1) - down, 0, last)
        before = np.minimum(place.astype(int), last - 1)
        part = (place - before)[:, None, None]
        out[i] = (1 - part) * values[i, before]
        out[i] += part * values[i, before + 1]
    return out


def _first(
    depth: NDArray,
    values: NDArray,
    limit: float,
    above: bool,
    reach: tuple[float, float],
    soil: bool,
) -> float:
    """Return the depth where the target begins in a column.

    With ``soil``, a first layer that is like the target and ends does
    not count.
    """
    start, last = reach
    gap = values - limit if above else limit - values
    good = (gap >= 0) & (depth >= start)
    if soil:
        run = np.logical_and.accumulate(gap >= 0)
        if (np.isfinite(gap) & (gap < 0)).any():
            good &= ~run
    inside = np.flatnonzero(good)
    if not inside.size:
        return last
    i = int(inside[0])
    if i == 0 or gap[i - 1] >= 0:
        return start
    part = gap[i - 1] / (gap[i - 1] - gap[i])
    found = depth[i - 1] + part * (depth[i] - depth[i - 1])
    return max(float(found), start)


def _limits(name: str, given: Any) -> tuple[float, float]:
    try:
        low, high = given
        low = -np.inf if low is None else float(low)
        high = np.inf if high is None else float(high)
    except (TypeError, ValueError):
        raise ValidationError(
            f"`{name}` must have two limits, such as (100, None). "
            f"Got {given!r}."
        ) from None
    if not low < high:
        raise ValidationError(
            f"The first limit of `{name}` must be the lowest. Got "
            f"{given!r}."
        )
    return low, high
