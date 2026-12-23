from __future__ import annotations

import itertools
import warnings
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.progress import current_tracker
from ..api.registry import Reference, register
from ..api.typing import ArrayLike, NDArray, Stations, SurveyLike
from ..base import BaseSurveyModel
from ..compat.sklearn import (
    COUNT,
    FRACTION,
    NOT_NEGATIVE,
    NUMBER,
    POSITIVE,
    SEED,
    StrOptions,
    validate_params,
)
from ..decorators import with_docs
from ..exceptions import (
    ConvergenceWarning,
    SurveyError,
    ValidationError,
)
from ..forward import FlowSolver
from ..inversion import invert_smooth
from ..io import read_flow_tests
from ..mesh import Mesh2D
from ..utils.units import FLOW_UNITS, to_si
from ..utils.validation import check_option

if TYPE_CHECKING:
    from matplotlib.axes import Axes

# Fewer drawdowns than this can not show a section.
_FEW = 6
# Exponents that are tried for the law.
_TRIED = np.arange(-4, 4.1, 0.25)
# A mesh line this close to a point (part of a cell) moves to it.
_CLOSE = 0.4
# Two laws explain the tests as well when their misfits are this close.
_ALIKE = 1.15


@register(
    "hydrogeology.section",
    summary="Permeability between boreholes, guided by ERT or IP",
    status="experimental",
    assumptions=(
        "The drawdown is steady, and small compared with the "
        "thickness of the aquifer. The pumped and observed intervals "
        "are short compared with their distance. The ground does not "
        "change across the line."
    ),
    reference=Reference(
        authors=("Römhild, L.", "Fiandaca, G.", "Bayer, P."),
        year=2024,
        title=(
            "Joint inversion of induced polarization and hydraulic "
            "tomography data for hydraulic conductivity imaging"
        ),
        journal="Geophysical Journal International",
        volume="238",
        pages="960-973",
        doi="10.1093/gji/ggae197",
    ),
)
@with_docs(SHARED_DOCS)
class HydraulicSection(BaseSurveyModel):
    """Find the hydraulic conductivity between boreholes of a line.

    Pumping tests measure how water flows, but only between a few
    boreholes. The electrical section sees all the ground, but not the
    water flow. This method joins them. The hydraulic conductivity
    ``k`` follows a power law of the resistivity, or of the
    normalized chargeability with an :class:`~watex.IP` section. The
    law is not taken from a book: the pumping tests of your site give
    it, and ``k`` leaves it where they need it.

    Parameters
    ----------
    %(flow_unit)s
    error : float, default=0.05
        Usual error of the drawdowns, as a part of their value.
    max_iter : int, default=15
        Largest number of iterations.
    %(verbose)s

    Attributes
    ----------
    section_ : DataFrame
        One row for each block of the electrical section: ``x``,
        ``depth`` and ``elevation`` (m), ``conductivity``: the
        hydraulic one (m/s), ``law``: what the law alone gives (m/s),
        and ``coverage``: how much the tests depend on the block, 1
        for the best one. Trust the values between the boreholes only.
    mean_conductivity_ : float
        Mean between the boreholes (m/s), on a logarithmic scale.
    guide_ : str
        The property that guides ``k``: ``"normalized"`` for an IP
        section, otherwise ``"resistivity"``.
    exponent_ : float
        Exponent of this property in the law.
    misfit_ : float
        Usual difference between the drawdowns and the section (%%).
    n_data_ : int
        Drawdowns used.
    data_ : DataFrame
        The tests, with ``predicted``: the drawdown of the section.
    fit_log_ : list of str
        What WATex decided, and what to check.

    Examples
    --------
    >>> import numpy as np
    >>> import watex as wx
    >>> plan = wx.make_survey(
    ...     "dipole_dipole", n_electrodes=16, spacing=4
    ... )
    >>> mesh = wx.Mesh2D.from_survey(plan)
    >>> sand = mesh.box(depth=(4, 10))
    >>> line = wx.Ground2D(mesh, np.where(sand, 200, 40)).simulate(
    ...     plan, random_state=0
    ... )
    >>> k = np.where(sand, 1e-3, 1e-5)
    >>> places = [(x, d) for x in (20, 32, 44) for d in (2, 6, 9)]
    >>> tests = wx.simulate_flow_tests(
    ...     mesh, k, places, random_state=0
    ... )
    >>> ert = wx.ERT().fit(line)
    >>> water = wx.HydraulicSection().fit(tests, guide=ert)
    >>> water.exponent_ > 1
    True
    """

    _kind = "Hydraulic conductivity section"
    _reader = staticmethod(read_flow_tests)
    _results = {
        "mean_conductivity": "m/s",
        "exponent": "",
        "misfit": "%",
        "n_data": "",
    }

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "flow_unit": [StrOptions(FLOW_UNITS)],
        "error": FRACTION,
        "max_iter": COUNT,
    }

    def __init__(
        self,
        *,
        flow_unit: str = "m3/h",
        error: float = 0.05,
        max_iter: int = 15,
        verbose: int | bool | None = None,
    ) -> None:
        self.flow_unit = flow_unit
        self.error = error
        self.max_iter = max_iter
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    @validate_params(
        {
            "water_table": NUMBER,
        }
    )
    def fit(
        self,
        data: SurveyLike,
        *,
        guide: Any,
        water_table: float = 0.0,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> HydraulicSection:
        """Find the section.

        Parameters
        ----------
        %(data_survey)s
            See :func:`~watex.read_flow_tests` for its columns.
        guide : ERT or IP
            The fitted electrical section of the same line.
        water_table : float, default=0
            Depth of the water before pumping (m).
        %(columns)s
        %(sheet)s

        Returns
        -------
        HydraulicSection
            The fitted object.
        """
        for name in ("section_", "blocks_", "mesh_"):
            if not hasattr(guide, name):
                raise ValidationError(
                    "`guide` must be an ERT or IP object, after "
                    f"`fit`. Got {type(guide).__name__}."
                )
        tests = read_flow_tests(data, columns=columns, sheet=sheet)
        log = list(tests.attrs["log"])
        if len(tests) < _FEW:
            raise SurveyError(
                f"At least {_FEW} drawdowns are needed, got "
                f"{len(tests)}."
            )
        blocks = guide.blocks_
        solver, cell = _prepare(
            tests, guide.mesh_, blocks, water_table
        )
        flow = to_si(tests["flow"], self.flow_unit)
        usual = np.log(flow * solver.factor)
        observed = np.log(tests["drawdown"].to_numpy()) - usual

        place = guide.section_[["x", "depth", "elevation"]].copy()
        between = _between(tests, place, water_table)
        name, known = _guide(guide.section_, between)
        power, law, found, doubt = self._find(
            solver, cell, observed, known, blocks.links
        )
        logs = law + found.model
        area = np.outer(
            np.diff(blocks.depth), np.diff(blocks.x)
        ).ravel()
        seen = np.sqrt((found.change**2).sum(axis=0)) / area
        self.section_ = place.assign(
            conductivity=np.exp(logs),
            law=np.exp(law),
            coverage=seen / seen.max(),
        )
        self.mean_conductivity_ = float(
            np.exp(np.average(logs[between], weights=area[between]))
        )
        self.guide_, self.exponent_ = name, power
        left = found.predicted - observed
        self.misfit_ = float(
            100 * np.sqrt(np.average(left**2, weights=found.weight))
        )
        self.n_data_ = len(tests)
        self.data_ = tests.assign(
            predicted=np.exp(found.predicted + usual)
        )
        self._line = guide.survey_.electrodes
        self._ground = guide.survey_.topography
        if water_table == 0:
            log.append(
                "The water table is at the ground surface. If not, "
                "give its depth with `water_table`."
            )
        if doubt:
            log.append(
                "The tests do not tell whether k rises or falls with "
                f"the {name}: both explain them nearly as well. "
                "Compare with the drill cuttings before using the "
                "section."
            )
        elif abs(power) == _TRIED[-1]:
            log.append(
                f"The exponent of the law is at its limit of "
                f"{_TRIED[-1]:g}: the electrical section shows less "
                "contrast than the ground, or not the same layers. "
                "The values are uncertain, and the section can even "
                "be upside down. Compare with the drill cuttings."
            )
        if not found.converged:
            warnings.warn(
                f"The section still changed after {self.max_iter} "
                "iterations. Increase `max_iter`.",
                ConvergenceWarning,
                stacklevel=3,
            )
        return self._finish(log)

    def _find(
        self,
        solver: FlowSolver,
        cell: NDArray,
        observed: NDArray,
        known: NDArray,
        links: NDArray,
    ) -> tuple[float, NDArray, Any, bool]:
        """Return the exponent, the law, the change, and a doubt.

        The doubt is True if a law of the other sign is as good.
        """

        def predict(logs: NDArray) -> NDArray:
            return np.log(solver.response(np.exp(-logs[cell])))

        def try_law(power: float) -> tuple[float, float, NDArray]:
            power = float(power)
            left = predict(power * known) - observed
            # A larger constant lowers all the drawdowns alike.
            constant = np.median(left)
            size = float(np.mean(np.abs(left - constant)))
            return size, power, constant + power * known

        with current_tracker().stage("laws", len(_TRIED)) as progress:
            laws = []
            for exponent in _TRIED:
                laws.append(try_law(exponent))
                progress.step(exponent=exponent, misfit=laws[-1][0])
        size, power, law = min(laws, key=lambda law: law[0])
        others = [other[0] for other in laws if other[1] * power <= 0]
        doubt = min(others, default=np.inf) < _ALIKE * size

        def derive(change: NDArray) -> tuple[NDArray, NDArray]:
            response, slope = solver.sensitivity(
                np.exp(-(law + change)[cell]), cell
            )
            return np.log(response), -slope

        found = invert_smooth(
            lambda change: predict(law + change),
            derive,
            observed,
            error=np.full(len(observed), float(self.error)),
            links=links,
            start=np.zeros(len(law)),
            max_iter=self.max_iter,
        )
        return power, law, found, bool(doubt)

    @with_docs(SHARED_DOCS)
    def plot(
        self,
        ax: Axes | None = None,
        *,
        kind: str = "conductivity",
        levels: ArrayLike | None = None,
        title: str | None = None,
        stations: Stations = False,
    ) -> Axes:
        """Draw the section with the tested intervals.

        Parameters
        ----------
        %(ax)s
        kind : {"conductivity", "law"}, default="conductivity"
            ``"law"`` for what the electrical section alone gives.
        %(levels)s
        title : str, optional
            By default, the name of the property.
        %(stations)s

        Returns
        -------
        matplotlib Axes
        """
        from ..plotting import plot_section

        self._check_fitted()
        check_option(kind, ("conductivity", "law"), "kind")
        tests, table = self.data_, self.section_
        x = np.concatenate([tests["pump_x"], tests["x"]])
        depth = np.concatenate([tests["pump_depth"], tests["depth"]])
        # Only the part between the boreholes is known.
        limits = [x.min(), x.max()], [0.0, 1.15 * depth.max()]
        zone = np.array(list(itertools.product(*limits))).T
        if levels is None:
            shown = table["x"].between(*limits[0])
            shown &= table["depth"] <= limits[1][1]
            values = np.log10(table.loc[shown, "conductivity"])
            levels = np.logspace(values.min(), values.max(), 12)
        height = self._ground["elevation"].to_numpy()
        flat = np.ptp(height) == 0
        ax = plot_section(
            ax,
            table["x"].to_numpy(),
            table["depth"].to_numpy(),
            table[kind].to_numpy(),
            levels,
            label="Hydraulic conductivity (m/s)",
            title=title or "Hydraulic conductivity",
            electrodes=self._line["x"].to_numpy(),
            zone=(zone[0], zone[1]),
            ground=None
            if flat
            else (self._ground["x"].to_numpy(), height),
            stations=stations,
        )
        surface = (
            np.zeros(len(x))
            if flat
            else np.interp(x, self._ground["x"], height)
        )
        ax.plot(
            x,
            surface - depth,
            linestyle="none",
            marker="s",
            markersize=4,
            color="white",
            markeredgecolor="black",
            zorder=6,
        )
        return ax


@with_docs(SHARED_DOCS)
@validate_params(
    {
        "flow": POSITIVE,
        "flow_unit": [StrOptions(FLOW_UNITS)],
        "noise": NOT_NEGATIVE,
        "random_state": SEED,
    }
)
def simulate_flow_tests(
    mesh: Mesh2D,
    conductivity: ArrayLike,
    places: ArrayLike,
    *,
    flow: float = 1.0,
    flow_unit: str = "m3/h",
    noise: float = 0.05,
    random_state: Any = None,
) -> pd.DataFrame:
    """Simulate pumping tests between boreholes, to plan them.

    Each place is pumped in turn, and the drawdown is observed in the
    other boreholes.

    Parameters
    ----------
    mesh : Mesh2D
        The cells. Its top is the water table.
    conductivity : array-like
        Hydraulic conductivity of each cell (m/s).
    places : array-like of shape (n_places, 2)
        Position on the line and depth of each interval (m).
    flow : float, default=1
        Pumping rate.
    flow_unit : str, default="m3/h"
        Its unit.
    noise : float, default=0.05
        Usual error of the drawdown, as a part of its value.
    %(random_state)s

    Returns
    -------
    DataFrame
        A table that :class:`HydraulicSection` reads.
    """
    from sklearn.utils import check_random_state

    k = np.broadcast_to(
        np.asarray(conductivity, dtype=float), (mesh.n_cells,)
    )
    if not (k > 0).all():
        raise ValidationError("`conductivity` must be more than 0.")
    place = np.asarray(places, dtype=float)
    if place.ndim != 2 or place.shape[1] != 2:
        raise ValidationError(
            "`places` needs a position and a depth for each interval."
        )
    pairs = [
        (i, j)
        for i, j in itertools.combinations(range(len(place)), 2)
        if place[i, 0] != place[j, 0]
    ]
    if not pairs:
        raise ValidationError("At least 2 boreholes are needed.")
    pumped, observed = np.array(pairs).T
    fine = _with_nodes(mesh, place)
    middle = fine.centers
    row = np.searchsorted(mesh.depth[1:-1], middle["depth"])
    column = np.searchsorted(mesh.x[1:-1], middle["x"])
    solver = FlowSolver(fine, place, pumped, observed)
    k = k[row * mesh.shape[1] + column]
    drawdown = (
        to_si(flow, flow_unit) * solver.factor * solver.response(1 / k)
    )
    random = check_random_state(random_state)
    drawdown *= np.exp(noise * random.standard_normal(len(drawdown)))
    return pd.DataFrame(
        {
            "pump_x": place[pumped, 0],
            "pump_depth": place[pumped, 1],
            "x": place[observed, 0],
            "depth": place[observed, 1],
            "flow": float(flow),
            "drawdown": drawdown,
        }
    )


def _prepare(
    tests: pd.DataFrame, mesh: Mesh2D, blocks: Any, table: float
) -> tuple[FlowSolver, NDArray]:
    """Return the solver, and the block of each of its cells."""
    ends = [
        tests[["pump_x", "pump_depth"]].to_numpy(),
        tests[["x", "depth"]].to_numpy(),
    ]
    place, row = np.unique(
        np.concatenate(ends), axis=0, return_inverse=True
    )
    pumped, observed = np.split(np.ravel(row), 2)
    if not (
        place[:, 0].min() >= blocks.x[0]
        and place[:, 0].max() <= blocks.x[-1]
        and place[:, 1].max() <= blocks.depth[-1]
    ):
        raise SurveyError(
            "Some intervals are outside of the electrical section, "
            f"which goes from {blocks.x[0]:g} to {blocks.x[-1]:g} m, "
            f"down to {blocks.depth[-1]:.3g} m."
        )
    if table < 0 or place[:, 1].min() < table:
        raise SurveyError(
            f"The water table is at {table:g} m, but an interval is "
            f"at {place[:, 1].min():g} m. Intervals must be under "
            "the water table."
        )
    # Water flows only under the water table, which follows the ground.
    under = mesh.depth[mesh.depth > table] - table
    wet = Mesh2D(
        mesh.x,
        np.concatenate([[0.0], under]),
        elevation=mesh.elevation - table,
    )
    place = place - [0.0, table]
    wet = _with_nodes(wet, place)
    middle = wet.centers
    across = np.searchsorted(blocks.x[1:-1], middle["x"])
    down = np.searchsorted(blocks.depth[1:-1], middle["depth"] + table)
    return (
        FlowSolver(wet, place, pumped, observed),
        down * (len(blocks.x) - 1) + across,
    )


def _with_nodes(mesh: Mesh2D, place: NDArray) -> Mesh2D:
    """Return the mesh with a node at each place."""
    x = _insert(mesh.x, place[:, 0])
    depth = _insert(mesh.depth, place[:, 1])
    return Mesh2D(
        x, depth, elevation=np.interp(x, mesh.x, mesh.elevation)
    )


def _insert(lines: NDArray, wanted: NDArray) -> NDArray:
    """Add limits, and remove the old ones that are too close."""
    wanted = np.unique(wanted)
    cell = np.interp(
        lines, (lines[1:] + lines[:-1]) / 2, np.diff(lines)
    )
    gap = np.abs(lines[:, None] - wanted).min(axis=1)
    keep = gap > _CLOSE * cell
    keep[[0, -1]] = True
    return np.unique(np.concatenate([lines[keep], wanted]))


def _between(
    tests: pd.DataFrame, place: pd.DataFrame, table: float
) -> NDArray:
    """Return True for the blocks between the tested intervals."""
    x = tests[["pump_x", "x"]].to_numpy()
    depth = tests[["pump_depth", "depth"]].to_numpy()
    return (
        place["x"].between(x.min(), x.max())
        & place["depth"].between(table, 1.15 * depth.max())
    ).to_numpy()


def _guide(
    section: pd.DataFrame, between: NDArray
) -> tuple[str, NDArray]:
    """Return the property that guides k, and its logarithm.

    Salt water changes the resistivity much more than the normalized
    chargeability, so an IP section is a better guide.
    """
    name = "normalized" if "normalized" in section else "resistivity"
    values = section[name].to_numpy()
    # A block without polarization still needs a logarithm.
    logs = np.log(np.maximum(values, 1e-2 * np.median(values)))
    return name, logs - logs[between].mean()
