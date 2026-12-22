from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

from ...api.docs import SHARED_DOCS
from ...api.progress import current_tracker
from ...api.registry import Reference, register
from ...api.typing import ArrayLike, NDArray, Stations, SurveyLike
from ...base import BaseSurveyModel
from ...decorators import with_docs
from ...exceptions import SurveyError, ValidationError
from ...forward import source_response
from ...inversion import solve_smooth
from ...io import read_sp
from ...mesh import Mesh2D
from ...utils.validation import check_option
from ..ert import ERT
from ..ert._blocks import Blocks, make_blocks

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

# How much the cost of a current grows with what the stations see of
# it. With 0 the currents are all near the surface, with 1 they are
# two times too deep. With 0.5 their depth is right on average, for
# simulated sources from 8 to 40 m deep under a line of 300 m.
_BALANCE = 0.5
# A zone goes down to this part of its largest current.
_EDGE = 0.4
# Zones weaker than this part of the strongest one are not listed.
_WEAK = 0.15


@register(
    "sp.section",
    summary="Where natural currents start and end in a section",
    status="experimental",
    assumptions=(
        "The flow is the same across the line.",
        "The resistivity of the ground is known.",
    ),
    reference=Reference(
        authors=(
            "Jardani, A.",
            "Revil, A.",
            "Bolève, A.",
            "Crespy, A.",
            "Dupont, J.-P.",
            "Barrash, W.",
            "Malama, B.",
        ),
        year=2007,
        title=(
            "Tomography of the Darcy velocity from self-potential "
            "measurements"
        ),
        journal="Geophysical Research Letters",
        volume="34",
        doi="10.1029/2007GL031907",
    ),
)
@with_docs(SHARED_DOCS)
class SPSection(BaseSurveyModel):
    """Find where moving water makes the self-potential of a line.

    Water that moves in the ground drags electric charges. Where the
    flow starts, slows down or comes out, a current enters or leaves
    the ground. This class finds these places in a section, and uses
    the resistivity of the ground, best from :class:`~watex.ERT` on
    the same line.

    With fresh water of usual acidity, the potential is positive where
    the water arrives, such as a spring or a pumped borehole during
    recovery, and negative where it leaves, such as a leak or an
    infiltration.

    Parameters
    ----------
    error : float, default=2.0
        Usual error of a potential (mV).
    depth : float, optional
        Depth of the section (m). By default, that of the resistivity
        section, or a third of the line.
    %(verbose)s

    Attributes
    ----------
    section_ : DataFrame
        ``x``, ``depth`` and ``elevation`` of each block (m), its
        ``resistivity`` (ohm.m) and ``source``, the current that
        starts in it (uA/m3).
    zones_ : DataFrame
        The main zones, the strongest first: ``water`` (``"arrives"``
        or ``"leaves"``), ``x``, ``depth`` and ``current``, for each
        metre across the line (mA/m).
    misfit_ : float
        Usual difference between the data and the model (mV).
    n_zones_ : int
        Number of zones.
    data_ : DataFrame
        ``station``, ``potential`` and ``predicted``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import watex as wx
    >>> x = np.arange(0, 201, 5.0)
    >>> away = np.log(np.hypot(x - 80, 15)) - np.log(
    ...     np.hypot(x - 140, 15)
    ... )
    >>> line = pd.DataFrame({"station": x, "potential": 30 * away})
    >>> flow = wx.SPSection().fit(line, resistivity=100)
    >>> flow.zones_.sort_values("x")["water"].tolist()
    ['leaves', 'arrives']
    """

    _kind = "Self-potential section"
    _reader = staticmethod(read_sp)
    _results = {"n_zones": "", "misfit": "mV", "n_data": ""}

    def __init__(
        self,
        *,
        error: float = 2.0,
        depth: float | None = None,
        verbose: int | bool | None = None,
    ) -> None:
        self.error = error
        self.depth = depth
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        data: SurveyLike,
        resistivity: ERT | float,
        *,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> SPSection:
        """Find the section.

        Parameters
        ----------
        %(data_survey)s
        resistivity : ERT or float
            A fitted section of the same line, with the same origin of
            the distances, or one value for all the ground (ohm.m).
        %(columns)s
        %(sheet)s

        Returns
        -------
        SPSection
            The fitted object.
        """
        self._check_options()
        profile = read_sp(data, columns=columns, sheet=sheet)
        log = list(profile.attrs["log"])
        if len(profile) < 6:
            raise SurveyError(
                f"The profile has {len(profile)} stations. At least 6 "
                "are needed."
            )
        x = profile["station"].to_numpy()
        tracker = current_tracker()
        with tracker.stage("mesh"):
            self._prepare(profile, resistivity, log)
        blocks, mesh = self.blocks_, self.mesh_
        inside = mesh.inside
        cell = np.where(inside, blocks.cell, -1)
        with tracker.stage("response of the blocks"):
            response = source_response(mesh, self._rho, x)[:, inside]
        corner = mesh.nodes.reshape(len(mesh.depth), len(mesh.x), 2)
        area = np.diff(mesh.x) * np.diff(mesh.depth)[:, None]
        area = area.ravel()[inside]
        count = blocks.links.shape[1]
        size = np.bincount(cell[inside], area, count)
        change = np.zeros((len(x), count))
        # The current of a block is spread over all its cells.
        np.add.at(change.T, cell[inside], (response * area).T)
        change /= size
        # Only differences between stations are measured.
        change -= change.mean(axis=0)
        observed = profile["potential"].to_numpy()
        level = observed.mean()
        with tracker.stage("section"):
            current = self._solve(change, observed - level, size)
        predicted = change @ current
        level += float((observed - level - predicted).mean())
        self.data_ = profile.assign(predicted=predicted + level)
        self.misfit_ = float(
            np.sqrt(np.mean((self.data_["predicted"] - observed) ** 2))
        )
        self.n_data_ = len(x)
        place, depth = blocks.centers
        ground = np.interp(place, mesh.x, mesh.elevation)
        rho = np.exp(
            np.bincount(
                cell[inside],
                area * np.log(self._rho[inside]),
                count,
            )
            / size
        )
        self.section_ = pd.DataFrame(
            {
                "x": place,
                "depth": depth,
                "elevation": ground - depth,
                "resistivity": rho,
                "source": 1000 * current / size,
            }
        )
        self._hills = bool(np.ptp(corner[0, :, 1]) > 0)
        self.zones_ = _find_zones(
            self.section_, current, blocks, change, observed
        )
        self.n_zones_ = len(self.zones_)
        if self.misfit_ > 2 * self.error:
            log.append(
                f"The section leaves {self.misfit_:.1f} mV, more than "
                "the error of the data. Sources beside the line or "
                "under the section, or a wrong resistivity, can "
                "explain it."
            )
        log.append(
            "Water arrives where the source is positive and leaves "
            "where it is negative. This is the usual sign with fresh "
            "water. Metal in the ground, such as pipes or ore, also "
            "makes a self-potential."
        )
        return self._finish(log)

    def _check_options(self) -> None:
        if not self.error > 0:
            raise ValidationError("`error` must be more than 0.")
        if self.depth is not None and not self.depth > 0:
            raise ValidationError("`depth` must be more than 0.")

    def _prepare(
        self,
        profile: pd.DataFrame,
        resistivity: ERT | float,
        log: list[str],
    ) -> None:
        """Set the mesh, its blocks and its resistivity."""
        x = profile["station"].to_numpy()
        if isinstance(resistivity, ERT):
            resistivity._check_fitted()
            line = resistivity.survey_.electrodes["x"]
            if x[0] < line.min() or x[-1] > line.max():
                raise SurveyError(
                    f"The stations go from {x[0]:g} to {x[-1]:g} m, "
                    f"but the resistivity section from "
                    f"{line.min():g} to {line.max():g} m. Give both "
                    "the same origin."
                )
            self.mesh_ = resistivity.mesh_
            self.blocks_ = resistivity.blocks_
            self._rho = resistivity.section_["resistivity"].to_numpy()[
                self.blocks_.cell
            ]
            if self.depth is not None:
                log.append(
                    "`depth` was not used: the resistivity section "
                    "gives the depth."
                )
            return
        try:
            rho = float(resistivity)
        except (TypeError, ValueError):
            raise ValidationError(
                "`resistivity` must be a fitted ERT or one value."
            ) from None
        if not rho > 0:
            raise ValidationError("`resistivity` must be more than 0.")
        depth = self.depth or np.ptp(x) / 3
        ground = (
            (x, profile["elevation"].to_numpy())
            if "elevation" in profile
            else None
        )
        self.mesh_ = Mesh2D.from_stations(
            x, depth=depth, topography=ground
        )
        self.blocks_ = make_blocks(
            self.mesh_, float(np.median(np.diff(x))) / 2, 1.0
        )
        self._rho = self.mesh_.fill(rho)

    def _solve(
        self, change: NDArray, data: NDArray, size: NDArray
    ) -> NDArray:
        """Return the current of each block (mA/m)."""
        seen = np.linalg.norm(change, axis=0)
        cost = (seen / seen.max()) ** _BALANCE / np.sqrt(size)
        return solve_smooth(
            change / self.error,
            data / self.error,
            np.diag(cost),
            least=0.0,
        )[0]

    @with_docs(SHARED_DOCS)
    def plot(
        self,
        kind: str = "all",
        ax: Axes | None = None,
        *,
        levels: ArrayLike | None = None,
        title: str | None = None,
        stations: Stations = False,
    ) -> Axes | Figure:
        """Draw the profile and the section.

        Parameters
        ----------
        kind : {"all", "profile", "section"}, default="all"
            ``"profile"`` for the measured and calculated potentials,
            ``"section"`` for the currents. ``"all"`` draws both, one
            over the other.
        ax : matplotlib Axes, optional
            Axes for one view. New ones are created by default.
        %(levels)s
        title : str, optional
            Name of the line.
        %(stations)s

        Returns
        -------
        matplotlib Axes for one view, Figure for both
        """
        from ._plot import draw_section

        self._check_fitted()
        check_option(kind, ("all", "profile", "section"), "kind")
        return draw_section(self, kind, ax, levels, title, stations)


def _find_zones(
    section: pd.DataFrame,
    current: NDArray,
    blocks: Blocks,
    change: NDArray,
    observed: NDArray,
) -> pd.DataFrame:
    """Return the groups of neighbors with a strong current."""
    source = section["source"].to_numpy()
    links = blocks.links != 0
    pairs = np.array([np.flatnonzero(row) for row in links])
    rows, near = [], []
    for name, sign in (("arrives", 1), ("leaves", -1)):
        part = sign * source
        if part.max() <= 0:
            continue
        good = part >= _EDGE * part.max()
        kept = pairs[good[pairs].all(axis=1)]
        graph = coo_array(
            (np.ones(len(kept)), (kept[:, 0], kept[:, 1])),
            shape=(len(source), len(source)),
        )
        _, group = connected_components(graph, directed=False)
        for one in np.unique(group[good]):
            own = good & (group == one)
            weight = np.abs(current[own])
            place = [
                np.average(section[c][own], weights=weight)
                for c in ("x", "depth")
            ]
            away = np.hypot(
                section["x"] - place[0], section["depth"] - place[1]
            )
            near.append(int(away.argmin()))
            rows.append((name, *place))
    table = pd.DataFrame(rows, columns=["water", "x", "depth"])
    # The section spreads a current over many blocks. One source in
    # each zone gives its strength better.
    table["current"] = np.linalg.lstsq(
        change[:, near], observed - observed.mean(), rcond=1e-6
    )[0]
    # A zone that needs the other sign only balances its neighbors.
    sign = np.where(table["water"] == "arrives", 1, -1)
    table = table[sign * table["current"] > 0]
    size = table["current"].abs()
    table = table[size >= _WEAK * size.max()]
    order = np.argsort(-table["current"].abs().to_numpy(dtype=float))
    return table.iloc[order].reset_index(drop=True)
