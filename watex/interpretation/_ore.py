"""Tonnes, grade and metal of an ore body, as ranges."""

from __future__ import annotations

import copy
from numbers import Real
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from ..api.docs import SHARED_DOCS
from ..api.registry import Reference, register
from ..api.typing import ArrayLike, NDArray
from ..base import BaseSurveyModel
from ..compat.sklearn import (
    POSITIVE,
    SEED,
    Interval,
    StrOptions,
    check_params,
    whole_from,
)
from ..decorators import with_docs
from ..exceptions import SurveyError, ValidationError
from ._block import GroundBlock
from ._drillholes import Drillholes
from ._grades import draw, learn, read_lines
from ._holes import _LONG
from ._quarry import _pair

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_CHANCES = {"P95": 5, "P50": 50, "P5": 95}
# Tonnes of metal in one tonne of ore, for a grade of 1.
_METAL = {"%": 1e-2, "g/t": 1e-6}
# A grade of 0 has no logarithm: this part of the cut-off is added.
_FLOOR = 0.05
# Without `top_cut`, no cell is richer than this many times the best
# piece of borehole, or than this many times the cut-off grade.
_RICHEST, _LEAST_TOP = 1.5, 5.0
_FEW = 4
# Polarized ground at more than this many cells of any sample.
_FAR = 2.5
_SIDES = 8
# With many boreholes, the ranges held the truth of simulated deposits
# less often than they said, because no model is exact. The doubt
# grows by this part for each borehole after the first ones.
_CAUTION, _SURE, _MOST = 0.025, 8, 0.3
# Cells around a borehole that it tells about.
_NEW = 2.0


class _Site(NamedTuple):
    """What does not change with the cut-off grade."""

    # The cells that the lines reach, and their places.
    known: NDArray
    place: NDArray
    reading: NDArray
    # The pieces of the boreholes.
    pieces: pd.DataFrame
    inside: NDArray
    top: float
    log: list[str]


@register(
    "interpretation.ore",
    summary="Tonnes, grade and metal of an ore body, as ranges",
    status="experimental",
    assumptions=(
        "The ore holds sulfides or other minerals that polarize, and "
        "ground that does not polarize has no ore. The relation of "
        "the grade with the chargeability is the same in the block."
    ),
    reference=Reference(
        authors=("Journel, A. G.",),
        year=1974,
        title="Geostatistics for conditional simulation of ore bodies",
        journal="Economic Geology",
        volume="69",
        pages="673-687",
        doi="10.2113/gsecongeo.69.5.673",
    ),
)
@with_docs(SHARED_DOCS)
class OreEstimate(BaseSurveyModel):
    """Estimate the tonnes, the grade and the metal of an ore body.

    The lines show where the ground is polarized, and the boreholes
    say how rich it is. WATex learns the relation of both at your
    site, then draws many possible deposits that agree with the
    boreholes. Each one has its tonnes and its metal over the cut-off
    grade, and together they make a range, not one number.

    This is an estimate to plan the exploration. Only a competent
    person can call it a mineral resource, and a reserve also needs a
    mining and economic study.

    Parameters
    ----------
    cutoff : float
        Lowest grade that is ore, in the unit of the grade.
    unit : {"%%", "g/t"}, default="%%"
        Unit of the grade.
    density : float or tuple of float, optional
        Tonnes in one cubic metre of ore, or its lowest and highest
        value. By default, the densities of the assays.
    piece : float, optional
        Length of the pieces of borehole (m). By default, the height
        of a cell of the block.
    top_cut : float, optional
        Highest grade that a cell can have. By default, 1.5 times the
        best piece of borehole. A few very rich samples, as in gold,
        need a lower one.
    n_random : int, default=200
        Number of possible deposits.
    random_state : int, RandomState or None, default=0
        Seed of these deposits.
    %(verbose)s

    Attributes
    ----------
    tonnage_low_, tonnage_, tonnage_high_ : float
        Ore over the cut-off grade (t), with 95, 50 and 5 chances in
        100 to have at least this.
    grade_ : float
        Mean grade of this ore, the middle of the possible deposits.
    metal_low_, metal_, metal_high_ : float
        Metal in this ore (t), before the losses of the mine and of
        the plant.
    ranges_ : DataFrame
        ``P95``, ``P50`` and ``P5`` of the ``tonnage``, the ``grade``
        and the ``metal``. Each row has its own order: the deposit
        with the most tonnes is not the richest one.
    grades_ : ndarray
        Expected grade of each cell of the block. NaN where the lines
        do not reach.
    chance_ : ndarray
        Chance that a cell is over the cut-off grade.
    link_ : float
        How the grade follows the chargeability here: near 1, twice
        the polarization is twice the grade; near 0, the lines say
        nothing of the grade and the boreholes work alone.
    pieces_ : DataFrame
        The pieces of borehole that were used, with their ``grade``
        and their ``depth`` under the ground (m).
    block_ : GroundBlock
        The block.
    fit_log_ : list of str
        What WATex decided, and what to check.

    See Also
    --------
    make_drillholes : Read the collars and the assays.
    TargetBodies : Bodies and first boreholes, before any assay.
    IP3D : Resistivity and chargeability of several lines.

    Notes
    -----
    The logarithm of the grade is a trend that follows the lines, plus
    a rest that is linked in space, as in kriging with an external
    drift. The distance of this link, its strength and the trend are
    not known, so each possible deposit has its own. The method was
    adjusted on simulated copper deposits. No real deposit was
    compared yet.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import watex as wx
    >>> plan = wx.make_survey(
    ...     "dipole_dipole", n_electrodes=20, spacing=20
    ... )
    >>> mesh = wx.Mesh2D.from_survey(plan)
    >>> ore = mesh.box(x=(150, 230), depth=(15, 60))
    >>> ground = wx.Ground2D(
    ...     mesh, mesh.fill(900), chargeability=np.where(ore, 90, 5)
    ... )
    >>> line = wx.IP().fit(ground.simulate(plan, random_state=0))
    >>> block = wx.make_block(
    ...     {
    ...         f"L{y}": (line, [(0, y), (380, y)])
    ...         for y in (0, 60, 120)
    ...     },
    ...     cell=20,
    ... )
    >>> collars = pd.DataFrame(
    ...     {
    ...         "hole": ["D1", "D2", "D3", "D4"],
    ...         "easting": [170, 210, 190, 270],
    ...         "northing": [0, 60, 120, 60],
    ...     }
    ... )
    >>> assays = pd.DataFrame(
    ...     [
    ...         (hole, z, z + 5, 0.8 if hole != "D4" and 15 <= z < 60
    ...          else 0.02)
    ...         for hole in collars["hole"]
    ...         for z in range(0, 80, 5)
    ...     ],
    ...     columns=["hole", "from", "to", "Cu"],
    ... )
    >>> holes = wx.make_drillholes(collars, assays, grade="Cu")
    >>> found = wx.OreEstimate(cutoff=0.3, density=2.8)
    >>> found = found.fit(block, holes)
    >>> list(found.ranges_)
    ['P95', 'P50', 'P5']
    >>> bool(found.tonnage_low_ < found.tonnage_ < found.tonnage_high_)
    True
    >>> bool(found.cut(0.5).tonnage_ < found.tonnage_)
    True
    """

    _kind = "Ore"
    _results = {
        "tonnage_low": "t",
        "tonnage": "t",
        "tonnage_high": "t",
        "grade": "",
        "metal_low": "t",
        "metal": "t",
        "metal_high": "t",
    }
    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "cutoff": POSITIVE,
        "unit": [StrOptions(_METAL)],
        "density": "no_validation",
        "piece": [*POSITIVE, None],
        "top_cut": [*POSITIVE, None],
        "n_random": [whole_from(50)],
        "random_state": SEED,
    }

    def __init__(
        self,
        cutoff: float,
        *,
        unit: str = "%",
        density: float | tuple[float, float] | None = None,
        piece: float | None = None,
        top_cut: float | None = None,
        n_random: int = 200,
        random_state: int | np.random.RandomState | None = 0,
        verbose: int | bool | None = None,
    ) -> None:
        self.cutoff = cutoff
        self.unit = unit
        self.density = density
        self.piece = piece
        self.top_cut = top_cut
        self.n_random = n_random
        self.random_state = random_state
        self.verbose = verbose

    def fit(
        self, block: GroundBlock, drillholes: Drillholes
    ) -> OreEstimate:
        """Estimate the ore.

        Parameters
        ----------
        block : GroundBlock
            Block with the chargeability or the phase: ``block_`` of
            :class:`~watex.IP3D`, or :func:`~watex.make_block`.
        drillholes : Drillholes
            See :func:`~watex.make_drillholes`. The boreholes without
            ore matter as much as the others.

        Returns
        -------
        OreEstimate
            The fitted object.
        """
        self._site = self._prepare(block, drillholes)
        self.block_ = block
        self.pieces_ = self._site.pieces
        self._random_density = self._read_density()
        self._floor = _FLOOR * self.cutoff
        count = self.pieces_["hole"].nunique()
        self._caution = 1 + float(
            np.clip(_CAUTION * (count - _SURE), 0, _MOST)
        )
        learned = self._learn(self._site.inside)
        self.link_ = float(
            sum(m.chance * m.slope[1] for m in learned.models)
            * learned.scale
        )
        self._draws = self._draw(
            learned, self._site.place, self._site.reading
        )
        return self._measure()

    def _prepare(
        self, block: GroundBlock, drillholes: Drillholes
    ) -> _Site:
        if not isinstance(block, GroundBlock):
            raise ValidationError(
                "`block` must come from make_block or IP3D. Got "
                f"{type(block).__name__}."
            )
        if not isinstance(drillholes, Drillholes):
            raise ValidationError(
                "`drillholes` must come from make_drillholes. Got "
                f"{type(drillholes).__name__}."
            )
        name = next(
            (
                n
                for n in ("chargeability", "phase")
                if n in block.values
            ),
            None,
        )
        if name is None:
            raise SurveyError(
                "The block has no chargeability and no phase. "
                "Resistivity alone does not show disseminated ore."
            )
        log = [*block.log, *drillholes.log]
        charge = block.values[name]
        known = block.covered() & np.isfinite(charge)
        if known.sum() < 10:
            raise SurveyError("The lines reach too few cells.")
        reading = np.zeros((*block.shape, 2))
        reading[known] = read_lines(
            charge[known], block.values["resistivity"][known]
        )
        depth, north, east = np.meshgrid(
            block.depth, block.northing, block.easting, indexing="ij"
        )
        place = np.stack([east, north, depth], axis=-1)[known]
        pieces = drillholes.composite(self.piece or block.cell[1])
        table, cells = _place_pieces(block, pieces)
        inside = known[tuple(cells.T)] & table["inside"].to_numpy()
        table = table.drop(columns="inside")
        if inside.sum() < 5:
            raise SurveyError(
                "The boreholes are outside of the ground that the "
                "lines reach. Check the coordinates."
            )
        if not inside.all():
            log.append(
                f"{(~inside).mean():.0%} of the boreholes is outside "
                "of the ground that the lines reach, and is not used."
            )
        table = table[inside].reset_index(drop=True)
        table.attrs["name"] = drillholes.grade
        cells = cells[inside]
        count = table["hole"].nunique()
        if count < _FEW:
            log.append(
                f"{count} boreholes are too few for a tonnage. Read "
                "the result as a target for the next ones."
            )
        best = float(table["grade"].max())
        if best < self.cutoff:
            log.append(
                "No borehole met ore over the cut-off grade. The "
                "result only says what can still be hidden."
            )
        site = _Site(
            *(known, place, reading[known], table),
            reading[tuple(cells.T)],
            self.top_cut
            or max(_RICHEST * best, _LEAST_TOP * self.cutoff),
            log,
        )
        self._warn_untested(block, site)
        return site

    def _warn_untested(self, block: GroundBlock, site: _Site) -> None:
        """Say when the strongest polarization has no borehole."""
        over = site.reading[:, 0]
        strong = over >= np.quantile(over, 0.95)
        samples = site.pieces[["easting", "northing", "depth"]]
        gap, _ = cKDTree(samples.to_numpy()).query(site.place[strong])
        part = float((gap > _FAR * block.cell[0]).mean())
        if part > 0.5:
            site.log.append(
                f"{part:.0%} of the strongest polarization has no "
                "borehole near it. The tonnage can be far too low: "
                "drill there first."
            )

    def _read_density(self) -> tuple[float, float]:
        if self.density is not None:
            return _pair("density", self.density, 0.5, 8)
        table = self._site.pieces
        some = pd.Series(dtype=float)
        if "density" in table:
            ore = table["grade"] >= self.cutoff
            some = table.loc[ore, "density"].dropna()
            if some.empty:
                some = table["density"].dropna()
        if some.empty:
            raise ValidationError(
                "Give `density` (t/m3), or a column density in the "
                "assays."
            )
        # The doubt on the mean, not the changes between samples.
        doubt = 1.645 * some.std(ddof=0) / np.sqrt(len(some))
        middle = float(some.mean())
        self._site.log.append(
            f"The density of the ore is {middle:.2f} t/m3, from "
            f"{len(some)} pieces of borehole."
        )
        return middle - doubt, middle + doubt

    def _learn(self, reading: NDArray, some: Any = slice(None)) -> Any:
        table = self._site.pieces[some]
        return learn(
            table[["easting", "northing", "depth"]].to_numpy(),
            np.log(table["grade"].to_numpy() + self._floor),
            reading[some],
            np.log(2 * self._floor),
        )

    def _draw(
        self, learned: Any, place: NDArray, reading: NDArray
    ) -> NDArray:
        scores = draw(
            *(learned, place, reading, self.n_random),
            *(self._random(), self._caution),
        )
        return np.clip(np.exp(scores) - self._floor, 0, self._site.top)

    def _random(self) -> np.random.Generator:
        seed = self.random_state
        if isinstance(seed, np.random.RandomState):
            seed = seed.randint(2**31)
        return np.random.default_rng(seed)

    def _add_up(self, grades: NDArray, cutoff: float) -> pd.DataFrame:
        """Return the tonnes, grade and metal of each deposit."""
        random = np.random.default_rng(1)
        heavy = random.uniform(*self._random_density, len(grades))
        ore = grades >= cutoff
        count = ore.sum(axis=1)
        sums = np.where(ore, grades, 0).sum(axis=1, dtype=float)
        mass = self.block_.cell_volume * heavy
        with np.errstate(invalid="ignore"):
            mean = np.where(
                count > 0, sums / np.maximum(count, 1), np.nan
            )
        return pd.DataFrame(
            {
                "tonnage": mass * count,
                "grade": mean,
                "metal": mass * sums * _METAL[self.unit],
            }
        )

    def _measure(self) -> OreEstimate:
        site = self._site
        log = list(site.log)
        self._deposits = self._add_up(self._draws, self.cutoff)
        self.ranges_ = _find_range(self._deposits)
        for name in ("tonnage", "metal"):
            for end, chance in (
                ("_low", "P95"),
                ("", "P50"),
                ("_high", "P5"),
            ):
                value = float(self.ranges_.loc[name, chance])
                setattr(self, f"{name}{end}_", value)
        self.grade_ = float(self.ranges_.loc["grade", "P50"])
        self.grades_ = self._spread_out(self._draws.mean(axis=0))
        self.chance_ = self._spread_out(
            (self._draws >= self.cutoff).mean(axis=0)
        )
        if abs(self.link_) < 0.3:
            log.append(
                "The grade hardly follows the chargeability here. "
                "Between the boreholes, the lines say little of it."
            )
        return self._finish(log)

    def _spread_out(self, values: NDArray) -> NDArray:
        out = np.full(self.block_.shape, np.nan)
        out[self._site.known] = values
        return out

    def cut(self, cutoff: float) -> OreEstimate:
        """Count the ore of the same deposits for another cut-off.

        Parameters
        ----------
        cutoff : float
            The new cut-off grade.

        Returns
        -------
        OreEstimate
            Another fitted object. This one does not change.
        """
        self._check_fitted()
        check_params({"cutoff": POSITIVE}, {"cutoff": cutoff})
        out = copy.copy(self)
        out.cutoff = cutoff
        return out._measure()

    def curve(self, cutoffs: ArrayLike | None = None) -> pd.DataFrame:
        """Return the tonnes and the grade for many cut-off grades.

        Parameters
        ----------
        cutoffs : array-like, optional
            The cut-off grades. By default, 12 of them around yours.

        Returns
        -------
        DataFrame
            One row for each ``cutoff``: ``tonnage``, ``grade`` and
            ``metal``, each one also with ``_low`` and ``_high``, the
            ends of its 90 percent range.
        """
        self._check_fitted()
        if cutoffs is None:
            cutoffs = self.cutoff * np.linspace(0.25, 3, 12)
        cutoffs = np.atleast_1d(np.asarray(cutoffs, float))
        if not (np.isfinite(cutoffs) & (cutoffs > 0)).all():
            raise ValidationError("`cutoffs` must be over 0.")
        rows = []
        for cutoff in cutoffs:
            table = _find_range(self._add_up(self._draws, cutoff))
            row = {"cutoff": cutoff}
            for name, values in table.iterrows():
                row[name] = values["P50"]
                row[f"{name}_low"] = values["P95"]
                row[f"{name}_high"] = values["P5"]
            rows.append(row)
        return pd.DataFrame(rows)

    def hide_boreholes(self) -> pd.DataFrame:
        """Hide each borehole, and find it from the others.

        It is the test to show before the tonnage: if the hidden
        boreholes are out of their range, so can the tonnage be.

        Returns
        -------
        DataFrame
            One row for each ``hole``: its mean ``grade``, and what
            the others expected there: ``expected``, and the ends
            ``low`` and ``high`` of the 90 percent range.
        """
        self._check_fitted()
        table, reading = self._site.pieces, self._site.inside
        names = table["hole"].unique()
        if len(names) < 3:
            raise SurveyError("Three boreholes or more are needed.")
        rows = []
        for name in names:
            hidden = (table["hole"] == name).to_numpy()
            place = table.loc[hidden, ["easting", "northing", "depth"]]
            found = self._draw(
                self._learn(reading, ~hidden),
                place.to_numpy(),
                reading[hidden],
            ).mean(axis=1)
            low, middle, high = np.percentile(found, [5, 50, 95])
            grade = float(table.loc[hidden, "grade"].mean())
            rows.append((name, grade, middle, low, high))
        names = ["hole", "grade", "expected", "low", "high"]
        return pd.DataFrame(rows, columns=names)

    def plan_boreholes(
        self, count: int = 3, *, dip: float = 60.0
    ) -> pd.DataFrame:
        """Choose the next boreholes, through the most likely ore.

        Each one crosses the ground with the most expected metal that
        no borehole has reached yet. On simulated deposits, this gave
        a better tonnage than boreholes on a grid.

        Parameters
        ----------
        count : int, default=3
            Number of boreholes.
        dip : float, default=60.0
            Angle with the horizontal (degrees). 90 is vertical.

        Returns
        -------
        DataFrame
            One row for each borehole: ``easting``, ``northing`` and
            ``elevation`` of its start, ``azimuth`` and ``dip``
            (degrees), ``length`` (m), the ``chance`` to meet ore on
            one cell or more, and ``metres``: the length of ore to
            expect.
        """
        self._check_fitted()
        check_params(
            {
                "count": [whole_from(1, 20)],
                "dip": [Interval(Real, 30, 90, closed="both")],
            },
            {"count": count, "dip": dip},
        )
        site, step = self._site, min(self.block_.cell) / 2
        ore = self._draws >= self.cutoff
        metal = np.where(ore, self._draws, 0).mean(axis=0)
        holes, paths = self._try_holes(dip, metal)
        near = _NEW * self.block_.cell[0]
        done = site.pieces[["easting", "northing", "depth"]].to_numpy()
        gap = cKDTree(done).query(site.place)[0]
        rows = []
        for _ in range(count):
            new = metal * (1 - np.exp(-((gap / near) ** 2)))
            best = int(np.argmax([new[path].sum() for path in paths]))
            path = paths[best]
            rows.append(
                (
                    *holes[best],
                    float(ore[:, path].any(axis=1).mean()),
                    float(ore[:, path].mean(axis=0).sum() * step),
                )
            )
            away = cKDTree(site.place[path]).query(site.place)[0]
            gap = np.minimum(gap, away)
        names = ["easting", "northing", "elevation", "azimuth", "dip"]
        names += ["length", "chance", "metres"]
        out = pd.DataFrame(rows, columns=names)
        out.index = pd.RangeIndex(1, len(out) + 1, name="borehole")
        return out

    def _find_across(self, metal: NDArray) -> float | None:
        """Return the azimuth across a long body, or None."""
        # The poor ground around the ore has the shape of the lines.
        some = metal > metal.max() / 3
        place, metal = self._site.place[some, :2], metal[some]
        if not metal.any():
            return None
        away = place - np.average(place, axis=0, weights=metal)
        size, axes = np.linalg.eigh((away * metal[:, None]).T @ away)
        if size[1] < _LONG**2 * size[0]:
            return None
        return float(np.degrees(np.arctan2(*axes[:, 0])))

    def _try_holes(
        self, dip: float, metal: NDArray
    ) -> tuple[NDArray, list[NDArray]]:
        """Return boreholes that can be drilled, and their cells.

        A borehole along the body would follow one part of it, and
        show a thickness that does not exist.
        """
        block, known = self.block_, self._site.known
        number = np.full(block.shape, -1)
        number[known] = np.arange(known.sum())
        north, east = np.nonzero(known.any(axis=0))
        across = self._find_across(metal)
        if dip > 89:
            turns = [0.0]
        elif across is None:
            turns = np.arange(_SIDES) * 360 / _SIDES
        else:
            turns = [across % 360, (across + 180) % 360]
        fall = np.radians(dip)
        step = min(block.cell) / 2
        long = block.depth[-1] / np.sin(fall)
        along = np.arange(step / 2, long, step)
        ground = block.elevation
        holes, paths = [], []
        for i, j in zip(north, east, strict=True):
            for turn in turns:
                side = np.radians(turn)
                x = block.easting[j] + along * np.cos(fall) * np.sin(
                    side
                )
                y = block.northing[i] + along * np.cos(fall) * np.cos(
                    side
                )
                level = ground[i, j] - along * np.sin(fall)
                cells, good = _find_cells(block, x, y, level)
                path = np.where(good, number[tuple(cells.T)], -1)
                met = path >= 0
                # Most of the borehole must be in the known ground.
                if met.mean() < 0.6:
                    continue
                end = along[met][-1] + step / 2
                paths.append(path[met])
                holes.append(
                    (
                        *(block.easting[j], block.northing[i]),
                        *(ground[i, j], turn, dip, end),
                    )
                )
        if not holes:
            raise SurveyError(
                "No borehole of this dip stays in the ground that the "
                "lines reach. Try a dip of 90."
            )
        return np.array(holes), paths

    def _find_progress(self, most: int = 8) -> pd.DataFrame:
        """Return the range after each number of boreholes."""
        table = self._site.pieces
        names = table["hole"].unique()
        rows = []
        steps = np.linspace(1, len(names), min(most, len(names)))
        for n in np.unique(steps.astype(int)):
            some = table["hole"].isin(names[:n]).to_numpy()
            found = self._draws
            if n < len(names):
                found = self._draw(
                    self._learn(self._site.inside, some),
                    self._site.place,
                    self._site.reading,
                )
            found = self._add_up(found, self.cutoff)["tonnage"]
            rows.append((n, *np.percentile(found, [5, 50, 95])))
        names = ["boreholes", "low", "middle", "high"]
        return pd.DataFrame(rows, columns=names)

    def plot(
        self,
        kind: str = "map",
        ax: Axes | None = None,
        *,
        holes: pd.DataFrame | None = None,
        height: float | None = None,
        view: tuple[float, float] = (28, -60),
    ) -> Axes:
        """Draw the ore.

        Parameters
        ----------
        kind : {"map", "body", "curve", "range"}, default="map"
            The thickness of ore that is expected under each place,
            with the lines and the boreholes; the cells with one
            chance in two or more to be ore, in 3D, colored by their
            expected grade; the tonnes and the grade against the
            cut-off grade; or the range of the tonnes against the
            number of boreholes, in the order of the table.
        ax : matplotlib Axes, optional
            Axes to draw on. New ones are created by default.
        holes : DataFrame, optional
            Boreholes to propose, from :meth:`plan_boreholes`, drawn
            in the map and with the body.
        height : float, optional
            How many times higher the body is drawn. By default, WATex
            chooses.
        view : tuple of float, default=(28, -60)
            Angles of the eye for the body: over the ground, and
            around it (degrees).

        Returns
        -------
        matplotlib Axes
        """
        from ._draw_ore import (
            draw_body,
            draw_curve,
            draw_map,
            draw_range,
        )

        self._check_fitted()
        check_params(
            {
                "kind": [
                    StrOptions(["map", "body", "curve", "range"])
                ],
                "height": [*POSITIVE, None],
            },
            {"kind": kind, "height": height},
        )
        if kind == "body":
            return draw_body(self, ax, holes, height, view)
        if kind == "curve":
            return draw_curve(self, ax)
        if kind == "range":
            return draw_range(self, ax)
        return draw_map(self, ax, holes)


def _find_range(deposits: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for name, values in deposits.items():
        some = values.dropna()
        rows[name] = (
            np.percentile(some, list(_CHANCES.values()))
            if len(some)
            else np.full(3, np.nan)
        )
    return pd.DataFrame(rows, index=list(_CHANCES)).T


def _find_cells(
    block: GroundBlock, x: NDArray, y: NDArray, level: NDArray
) -> tuple[NDArray, NDArray]:
    """Return the cells of these points, and those in the block."""
    side, height = block.cell
    j = np.round((x - block.easting[0]) / side).astype(int)
    i = np.round((y - block.northing[0]) / side).astype(int)
    good = (i >= 0) & (i < len(block.northing))
    good &= (j >= 0) & (j < len(block.easting))
    i = np.clip(i, 0, len(block.northing) - 1)
    j = np.clip(j, 0, len(block.easting) - 1)
    depth = block.elevation[i, j] - level
    k = np.floor(depth / height + 1e-9).astype(int)
    good &= (k >= 0) & (k < len(block.depth))
    k = np.clip(k, 0, len(block.depth) - 1)
    return np.column_stack([k, i, j]), good


def _place_pieces(
    block: GroundBlock, drillholes: Drillholes
) -> tuple[pd.DataFrame, NDArray]:
    """Give each piece its cell, and its depth under the ground."""
    table = drillholes.samples.copy()
    start = drillholes.collars.set_index("hole")
    x, y = (
        start.loc[table["hole"], name].to_numpy()
        for name in ("easting", "northing")
    )
    # The ground of the block is used at the collar: the elevation of
    # a GPS and that of the lines can differ by several metres.
    _, i, j = _find_cells(block, x, y, np.zeros(len(x)))[0].T
    ground = block.elevation[i, j]
    level = ground - table["down"].to_numpy()
    cells, good = _find_cells(
        *(block, table["easting"].to_numpy()),
        *(table["northing"].to_numpy(), level),
    )
    _, i, j = cells.T
    table["depth"] = block.elevation[i, j] - level
    table["inside"] = good
    return table, cells
