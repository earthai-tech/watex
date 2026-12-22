from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ...api.docs import SHARED_DOCS
from ...api.progress import current_tracker
from ...api.registry import Reference, register
from ...api.typing import NDArray, SurveyLike
from ...base import BaseSurveyModel
from ...decorators import with_docs
from ...exceptions import SurveyError, ValidationError
from ...io import read_sp
from ._shapes import SHAPES, Bodies, ShapeFinder, anomaly

if TYPE_CHECKING:
    from matplotlib.axes import Axes

# Most sources that "auto" can find.
_MOST = 4
# Position, depth, two sizes, the shape, and the search itself.
_UNKNOWN = 6
# Another shape is nearly as good if the misfit grows less than this.
_NEAR = 1.1


@register(
    "sp.sources",
    summary="Position, depth and shape of simple sources",
    status="experimental",
    assumptions=(
        "Each source is a sphere or a cylinder in a uniform ground.",
        "The line crosses over the middle of the sources.",
    ),
    reference=Reference(
        authors=(
            "Essa, Khalid S.",
            "Diab, Zein E.",
            "Mehanee, Salah A.",
        ),
        year=2023,
        title=(
            "Self-potential data inversion utilizing the Bat "
            "optimizing algorithm (BOA) with various application cases"
        ),
        journal="Acta Geophysica",
        volume="71",
        pages="567-586",
        doi="10.1007/s11600-022-00955-9",
    ),
)
@with_docs(SHARED_DOCS)
class SelfPotential(BaseSurveyModel):
    """Find the simple sources of a self-potential profile.

    It gives the position, the depth and the shape of the sources, and
    removes the drift along the line. It needs no first guess.

    Use it first, or without a resistivity section. With one,
    :class:`~watex.SPSection` shows where the water flows.

    Parameters
    ----------
    n_sources : int or "auto", default="auto"
        How many sources to find. ``"auto"`` adds a source only if the
        data really need it.
    shape : {"auto", "sphere", "horizontal cylinder", \
"vertical cylinder"}, default="auto"
        Shape of the sources. A horizontal cylinder is a flow along a
        channel or a fracture that the line crosses.
    max_depth : float, optional
        Largest depth of a source (m). Half of the line by default.
    %(verbose)s

    Attributes
    ----------
    sources_ : DataFrame
        One row for each source, the strongest first: ``x`` and
        ``depth`` of its center (m) with ``x_error`` and
        ``depth_error``, ``shape``, ``peak``, the largest potential
        that it makes on the line (mV), and ``angle``, the direction
        of its polarization (degrees, 90 is vertical).
    alternatives_ : DataFrame
        Depth and misfit of each source with every shape, because
        different shapes often explain the same profile.
    n_sources_ : int
        Number of sources.
    position_, depth_, peak_ : ndarray
        The same as in ``sources_``.
    misfit_ : float
        Usual difference between the data and the model (mV). Doubtful
        stations count less.
    data_ : DataFrame
        ``station``, ``potential``, ``predicted``, ``drift`` and
        ``weight``, which is low for a doubtful station.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import watex as wx
    >>> x = np.arange(0, 201, 5.0)
    >>> sp = -80 * (1 + ((x - 90) / 20) ** 2) ** -1.5
    >>> field = pd.DataFrame({"station": x, "potential": sp})
    >>> found = wx.SelfPotential().fit(field)
    >>> found.n_sources_, found.sources_["shape"][0]
    (1, 'sphere')
    >>> round(float(found.depth_[0]), 1)
    20.0
    """

    _kind = "Self-potential"
    _reader = staticmethod(read_sp)
    _results = {
        "n_sources": "",
        "position": "m",
        "depth": "m",
        "peak": "mV",
        "misfit": "mV",
    }

    def __init__(
        self,
        *,
        n_sources: int | str = "auto",
        shape: str = "auto",
        max_depth: float | None = None,
        verbose: int | bool | None = None,
    ) -> None:
        self.n_sources = n_sources
        self.shape = shape
        self.max_depth = max_depth
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        data: SurveyLike,
        *,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> SelfPotential:
        """Find the sources.

        Parameters
        ----------
        %(data_survey)s
        %(columns)s
        %(sheet)s

        Returns
        -------
        SelfPotential
            The fitted object.
        """
        self._check_options()
        profile = read_sp(data, columns=columns, sheet=sheet)
        log = list(profile.attrs["log"])
        x = profile["station"].to_numpy()
        observed = profile["potential"].to_numpy()
        auto = self.n_sources == "auto"
        needed = 2 + 5 * (1 if auto else self.n_sources)
        if len(x) <= needed:
            raise SurveyError(
                f"The profile has {len(x)} stations. At least "
                f"{needed + 1} are needed."
            )
        deepest = self.max_depth or np.ptp(x) / 2
        finder = ShapeFinder(x, observed, deepest)
        found = self._search(finder)
        self._publish(finder, found, log)
        if found is None:
            weight = np.ones(len(x))
            drift = finder.fit_drift(weight)[0]
            predicted = drift
        else:
            weight, drift = found.weight, finder.drift @ found.drift
            predicted = found.predicted
        self.data_ = profile.assign(
            predicted=predicted, drift=drift, weight=weight
        )
        left = self.data_["predicted"] - observed
        self.misfit_ = float(
            np.sqrt(np.average(left**2, weights=weight))
        )
        doubtful = int((weight < 0.25).sum())
        if doubtful:
            log.append(
                f"{doubtful} station(s) do not follow the others and "
                "count less."
            )
        return self._finish(log)

    def _check_options(self) -> None:
        count = self.n_sources
        whole = isinstance(count, (int, np.integer))
        if count != "auto" and not (whole and count >= 1):
            raise ValidationError(
                "`n_sources` must be 1 or more, or 'auto', got "
                f"{count!r}."
            )
        if self.shape != "auto" and self.shape not in SHAPES:
            raise ValidationError(
                f"`shape` must be 'auto' or one of {list(SHAPES)}, "
                f"got {self.shape!r}."
            )
        if self.max_depth is not None and not self.max_depth > 0:
            raise ValidationError("`max_depth` must be more than 0.")

    def _search(self, finder: ShapeFinder) -> Bodies | None:
        """Add sources one by one, as long as they are needed."""
        size = len(finder.x)
        auto = self.n_sources == "auto"
        most = _MOST if auto else self.n_sources
        names = list(SHAPES) if self.shape == "auto" else [self.shape]
        best: Bodies | None = None
        with current_tracker().stage("sources", most) as progress:
            for count in range(1, most + 1):
                if size <= 2 + 5 * count:
                    break
                known = () if best is None else best.shapes
                tried = [finder.fit(best, (*known, n)) for n in names]
                new = min(tried, key=lambda one: _score(finder, one))
                progress.step(
                    misfit=_misfit(finder, new), shape=new.shapes[-1]
                )
                if self.shape == "auto" and count > 1:
                    new = _change_shapes(finder, new)
                if auto:
                    # The same weights, or the costs do not compare.
                    before = (
                        finder.fit_drift(new.weight)[1]
                        if best is None
                        else finder.cost(best, new.weight)
                    )
                    total = new.weight.sum()
                    floor = 1e-12 * float(
                        finder.observed @ finder.observed
                    )
                    gain = total * np.log(
                        (before + floor) / (new.cost + floor)
                    )
                    if gain <= _UNKNOWN * np.log(size) or (
                        before <= floor
                    ):
                        break
                best = new
        return best

    def _publish(
        self, finder: ShapeFinder, found: Bodies | None, log: list[str]
    ) -> None:
        rows, others = [], []
        for i in range(0 if found is None else len(found.shapes)):
            shape, size = found.shapes[i], found.size[i]
            place, depth = found.place[i], found.depth[i]
            fine = np.linspace(finder.x[0], finder.x[-1], 2000)
            made = anomaly(fine, place, depth, shape) @ size
            rows.append(
                {
                    "x": place,
                    "depth": depth,
                    "shape": shape,
                    "peak": made[np.abs(made).argmax()],
                    "angle": np.degrees(np.arctan2(size[1], size[0])),
                    "x_error": found.error[0, i],
                    "depth_error": found.error[1, i],
                }
            )
        names = [
            "x",
            "depth",
            "shape",
            "peak",
            "angle",
            "x_error",
            "depth_error",
        ]
        table = pd.DataFrame(rows, columns=names)
        order = np.argsort(-table["peak"].abs().to_numpy(dtype=float))
        self.sources_ = table.iloc[order].reset_index(drop=True)
        for rank, i in enumerate(order):
            for name in SHAPES:
                shapes = list(found.shapes)
                same = shapes[i] == name
                shapes[i] = name
                one = (
                    found if same else finder.fit(found, tuple(shapes))
                )
                others.append(
                    {
                        "source": rank,
                        "shape": name,
                        "x": one.place[i],
                        "depth": one.depth[i],
                        "misfit": _misfit(finder, one),
                    }
                )
        self.alternatives_ = pd.DataFrame(
            others, columns=["source", "shape", "x", "depth", "misfit"]
        )
        self.n_sources_ = len(table)
        self.position_ = self.sources_["x"].to_numpy(dtype=float)
        self.depth_ = self.sources_["depth"].to_numpy(dtype=float)
        self.peak_ = self.sources_["peak"].to_numpy(dtype=float)
        self._size = None if found is None else found.size[order]
        if found is None:
            log.append(
                "No source was found: a drift explains the profile."
            )
            return
        least = _misfit(finder, found)
        for rank, group in self.alternatives_.groupby("source"):
            good = group[group["misfit"] <= _NEAR * least + 1e-9]
            if self.shape == "auto" and len(good) > 1:
                texts = ", ".join(
                    f"{r.shape} at {r.depth:.1f} m"
                    for r in good.itertuples()
                )
                log.append(
                    f"Several shapes explain source {rank + 1} almost "
                    f"as well: {texts}."
                )
        if (self.depth_ < 1.02 * finder.limits[0]).any():
            log.append(
                "The depth of a source is the smallest one that these "
                "stations can show: their spacing. It can be less."
            )
        deep = self.depth_ > 0.95 * finder.limits[1]
        if deep.any():
            log.append(
                "The depth of a source is the largest one allowed. "
                "The line is too short to know it."
            )

    @with_docs(SHARED_DOCS)
    def plot(self, ax: Axes | None = None) -> Axes:
        """Draw the profile, the model and the sources.

        Parameters
        ----------
        %(ax)s

        Returns
        -------
        matplotlib Axes
        """
        from ._plot import plot_profile

        self._check_fitted()
        return plot_profile(self, ax)

    def _model(self, x: NDArray) -> NDArray:
        """Return the potential of the sources and the drift."""
        data = self.data_
        out = np.interp(x, data["station"], data["drift"])
        for i, row in enumerate(self.sources_.itertuples()):
            out = out + (
                anomaly(x, row.x, row.depth, row.shape) @ self._size[i]
            )
        return out


def _change_shapes(finder: ShapeFinder, found: Bodies) -> Bodies:
    """Try the other shapes for the sources found before."""
    for i in range(len(found.shapes) - 1):
        for name in SHAPES:
            shapes = list(found.shapes)
            if shapes[i] == name:
                continue
            shapes[i] = name
            other = finder.fit(found, tuple(shapes))
            if _score(finder, other) < _score(finder, found):
                found = other
    return found


def _misfit(finder: ShapeFinder, found: Bodies) -> float:
    return float(np.sqrt(found.cost / found.weight.sum()))


def _score(finder: ShapeFinder, found: Bodies) -> float:
    """Return a cost that ignoring many stations does not improve."""
    left = np.abs(found.predicted - finder.observed)
    usual = np.sort(left)[: max(3, int(0.9 * len(left)))]
    return float(np.sqrt(np.mean(usual**2)))
