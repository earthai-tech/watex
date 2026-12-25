from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from ..api.docs import SHARED_DOCS
from ..api.typing import SurveyLike
from ..base import BaseSurveyModel
from ..compat.sklearn import (
    COUNT,
    FRACTION,
    NOT_NEGATIVE,
    POSITIVE,
    SEED,
    validate_params,
)
from ..decorators import with_docs
from ..exceptions import SurveyError, ValidationError
from ..io._table import read_table
from ..learning import GroundwaterRegressor, collect_features
from ..model_selection import SpatialBlockKFold, validate_spatially
from ..pipeline._plugins import make_step
from ..uncertainty import ConformalRegressor, check_coverage
from ..utils.geo import to_utm
from ..utils.validation import find_columns

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_PLACE = ["easting", "northing"]
# Without `block_size`, the region is cut in about this many blocks on
# its longest side.
_BLOCKS = 10
_FOLDS = 5
# Fewer known boreholes than this teach nothing reliable.
_LEAST = 20

_DOCS = SHARED_DOCS | {
    "surveys": """
        surveys : str, path-like, DataFrame or dict
            A table with one row for each site: its name in ``site``,
            its features, and its coordinates if you know them. Or the
            surveys of each site, as files or as fitted objects:
            ``{"S1": {"erp": "s1_erp.csv", "ves": "s1_ves.csv"}}`` or
            ``{"S1": [erp, ves]}``. The names are those of
            :func:`~watex.show_plugins`.
        """,
}


@with_docs(_DOCS)
class GroundwaterExploration(BaseSurveyModel):
    """Choose where to drill, from known boreholes to ranked sites.

    It joins the steps that you can also run one by one: read the
    surveys, learn the flow of known boreholes, check the model in new
    areas, and rank the new sites by their chance of success.

    Parameters
    ----------
    estimator : str or estimator, default="random_forest"
        See :class:`~watex.GroundwaterRegressor`.
    minimum_flow : float, default=1.0
        A borehole is a success above this flow, in the unit of your
        data.
    coverage : float, default=0.9
        Part of the new boreholes whose flow must be inside the
        interval.
    features : list of str, optional
        Columns to learn from. By default, all of them except names,
        positions and what is known only after drilling.
    block_size : float, optional
        Side of the areas used to test the model (m). By default, a
        tenth of the region.
    %(random_state)s
    %(verbose)s

    Attributes
    ----------
    n_boreholes_ : int
        Known boreholes used.
    score_ : float
        R2 of the flow at sites that the model did not see. With 0, it
        is no better than the mean flow.
    real_coverage_ : float
        Part of these sites whose flow was inside the interval.
    interval_width_ : float
        Usual width of the intervals, in the unit of the flow.
    model_ : ConformalRegressor
        The fitted model.
    validation_ : DataFrame or None
        Scores of a simple guess, at random sites and in new areas.
        None without coordinates.
    data_ : DataFrame
        The known boreholes, as WATex read them.
    fit_log_ : list of str
        What WATex decided, and what to check.

    See Also
    --------
    GroundwaterRegressor : The model.
    ConformalRegressor : The intervals.

    Examples
    --------
    >>> import watex as wx
    >>> known = wx.datasets.load_bagoue()
    >>> known = known[known["flow"] > 0]
    >>> study = wx.GroundwaterExploration(
    ...     "ridge", features=["power", "magnitude"]
    ... )
    >>> study = study.fit(known[:300])
    >>> sites = study.predict(known[300:].drop(columns="flow"))
    >>> list(sites.columns[:4])
    ['rank', 'chance', 'flow', 'low']
    """

    _kind = "Groundwater exploration"
    _results = {
        "n_boreholes": "",
        "score": "",
        "real_coverage": "",
        "interval_width": "",
    }

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "estimator": "no_validation",
        "minimum_flow": NOT_NEGATIVE,
        "coverage": FRACTION,
        "features": ["array-like", None],
        "block_size": [*POSITIVE, None],
        "random_state": SEED,
    }

    def __init__(
        self,
        estimator: Any = "random_forest",
        *,
        minimum_flow: float = 1.0,
        coverage: float = 0.9,
        features: Sequence[str] | None = None,
        block_size: float | None = None,
        random_state: Any = None,
        verbose: int | bool | None = None,
    ) -> None:
        self.estimator = estimator
        self.minimum_flow = minimum_flow
        self.coverage = coverage
        self.features = features
        self.block_size = block_size
        self.random_state = random_state
        self.verbose = verbose

    @with_docs(_DOCS)
    def fit(
        self,
        surveys: SurveyLike | Mapping[str, Any],
        boreholes: SurveyLike | None = None,
        *,
        columns: Mapping[str, str] | None = None,
    ) -> GroundwaterExploration:
        """Learn from the known boreholes and test the model.

        Parameters
        ----------
        %(surveys)s
        boreholes : str, path-like or DataFrame, optional
            A table with ``site`` and ``flow``. Leave it out when the
            first table has the flow.
        %(columns)s

        Returns
        -------
        GroundwaterExploration
            The fitted object.
        """
        log: list[str] = []
        table = _read_sites(surveys, columns, log)
        if boreholes is not None:
            table = _join(table, boreholes, columns, log)
        if "flow" not in table:
            raise SurveyError(
                "The flow of the boreholes is not in the table. Give "
                "it as `boreholes`, with the columns site and flow."
            )
        unknown = table["flow"].isna()
        if unknown.any():
            log.append(
                f"{unknown.sum()} site(s) without a flow were left "
                "out."
            )
            table = table[~unknown]
        if len(table) < _LEAST:
            raise SurveyError(
                f"{len(table)} boreholes with a flow are not enough "
                f"to learn from. At least {_LEAST} are needed, and "
                "100 or more are better."
            )
        flow = table["flow"].to_numpy(dtype=float)
        X = table.drop(columns="flow")

        cv, places = self._areas(X, log)
        model = ConformalRegressor(
            GroundwaterRegressor(
                self.estimator,
                features=self.features,
                random_state=self.random_state,
            ),
            coverage=self.coverage,
            cv=cv,
        ).fit(X, flow, groups=places)
        learned = model.estimator_
        log += learned.fit_log_
        # The errors are those of sites that the model did not see.
        found = flow - model.errors_unscaled_
        spread = np.sum((flow - flow.mean()) ** 2)
        self.score_ = float(1 - np.sum((flow - found) ** 2) / spread)
        test = check_coverage(model, X, flow, cv=cv, groups=places)
        self.real_coverage_ = float(test.loc["all", "coverage"])
        self.interval_width_ = float(test.loc["all", "size"])
        self.validation_ = None
        if places is not None:
            self.validation_ = validate_spatially(
                model.estimator,
                X,
                flow,
                places=places,
                block_size=cv.block_size,
                n_splits=_FOLDS,
            )
        if self.score_ < 0.2:
            log.append(
                f"The model explains little of the flow (R2 "
                f"{self.score_:.2f}). Do not choose a site with it."
            )
        if self.real_coverage_ < self.coverage - 0.05:
            log.append(
                f"The intervals held {self.real_coverage_:.0%} of the "
                f"flows, less than the {self.coverage:.0%} asked."
            )
        self.model_, self.data_ = model, table
        self.n_boreholes_ = len(table)
        return self._finish(log)

    def _areas(
        self, X: pd.DataFrame, log: list[str]
    ) -> tuple[Any, pd.DataFrame | None]:
        """Choose how to split the boreholes to test the model."""
        random = KFold(_FOLDS, shuffle=True, random_state=0)
        if not set(_PLACE) <= set(X):
            log.append(
                "No coordinates were found, so the model was tested "
                "at random sites. This can be too optimistic for a "
                "new area."
            )
            return random, None
        places = X[_PLACE]
        if places.isna().any(axis=None):
            raise SurveyError(
                f"{places.isna().any(axis=1).sum()} borehole(s) have "
                "no coordinates. Complete them, or remove the columns "
                "easting and northing."
            )
        longest = float(np.ptp(places.to_numpy(), axis=0).max())
        size = self.block_size or longest / _BLOCKS
        if not size > 0:
            raise SurveyError(
                "All the boreholes are at the same place. Check their "
                "coordinates."
            )
        log.append(
            f"The model was tested in areas of {size / 1000:.3g} km."
        )
        return SpatialBlockKFold(_FOLDS, block_size=size), places

    @with_docs(_DOCS)
    def predict(
        self,
        surveys: SurveyLike | Mapping[str, Any],
        *,
        columns: Mapping[str, str] | None = None,
    ) -> pd.DataFrame:
        """Rank new sites, the best one first.

        Parameters
        ----------
        %(surveys)s
        %(columns)s

        Returns
        -------
        DataFrame
            One row for each site: ``rank``; ``chance`` of a flow
            above ``minimum_flow``, from 0 to 1; expected ``flow``
            with its interval, ``low`` and ``high``; ``caution``, the
            features outside the range of the known boreholes; then
            the coordinates.
        """
        self._check_fitted()
        table = _read_sites(surveys, columns, [])
        out = self.model_.predict_interval(table)
        out = out.rename(columns={"prediction": "flow"})
        chance = self.model_.predict_chance(table, self.minimum_flow)
        out.insert(0, "chance", chance)
        out["caution"] = self._outside(table)
        for name in _PLACE:
            if name in table:
                out[name] = table[name]
        out = out.sort_values(
            ["chance", "flow"], ascending=False, kind="stable"
        )
        out.insert(0, "rank", np.arange(1, len(out) + 1))
        return out

    def _outside(self, table: pd.DataFrame) -> list[str]:
        """Name the features that no known borehole looks like."""
        notes: list[list[str]] = [[] for _ in range(len(table))]
        for name in self.model_.estimator_.features_:
            known, new = self.data_[name].dropna(), table[name]
            if pd.api.types.is_numeric_dtype(known):
                values = pd.to_numeric(new, errors="coerce")
                far = (values < known.min()) | (values > known.max())
            else:
                far = ~new.isin(known.unique())
            far |= new.isna()
            for i in np.flatnonzero(far):
                notes[i].append(name)
        return [", ".join(n) for n in notes]

    @validate_params(
        {
            "n_sites": COUNT,
        }
    )
    def plot(
        self,
        sites: pd.DataFrame | None = None,
        ax: Axes | None = None,
        *,
        n_sites: int = 20,
        points: Mapping[str, Any] | None = None,
        fit: bool | Mapping[str, Any] | None = None,
    ) -> Axes:
        """Draw the ranked sites, or the quality of the model.

        Parameters
        ----------
        sites : DataFrame, optional
            Result of ``predict``. Each site is drawn with its flow
            and its interval. Without it, the known flows are compared
            with the predicted ones.
        ax : matplotlib Axes, optional
            Axes to draw on. New ones are created by default.
        n_sites : int, default=20
            Draw this many of the best sites.
        points : dict, optional
            How to draw the known flows: ``marker``, ``size``,
            ``color``, ``edge``, ``edge_width`` and ``alpha``. By
            default, the option ``points`` of
            :func:`~watex.set_options`.
        fit : bool or dict, optional
            Draw the line y = ax + b that fits the points, with its
            R2 and the R2 of the predictions. ``False`` removes it,
            and a dict changes ``color``, ``width``, ``line``,
            ``equation``, ``r2`` or ``place``. By default, the option
            ``fit_line``.

        Returns
        -------
        matplotlib Axes
        """
        from ._plot import plot_quality, plot_ranking

        self._check_fitted()
        if sites is None:
            return plot_quality(self, ax, points, fit)
        return plot_ranking(self, sites.head(n_sites), ax)


def _read_sites(
    surveys: Any,
    columns: Mapping[str, str] | None,
    log: list[str],
) -> pd.DataFrame:
    """Return one row for each site, with its name as index."""
    if isinstance(surveys, Mapping):
        table = collect_features(
            {site: _measure(site, s) for site, s in surveys.items()}
        )
        table.index.name = "site"
        table = _to_metres(table, log)
    else:
        table = _read_named(surveys, columns, log)
    return table


def _to_metres(table: pd.DataFrame, log: list[str]) -> pd.DataFrame:
    """Add easting and northing when only the degrees are there."""
    if set(_PLACE) <= set(table) or not (
        {"longitude", "latitude"} <= set(table)
    ):
        return table
    known = table[["longitude", "latitude"]].notna().all(axis=1)
    table[_PLACE] = np.nan
    if known.any():
        east, north, _ = to_utm(
            table.loc[known, "latitude"].to_numpy(),
            table.loc[known, "longitude"].to_numpy(),
        )
        table.loc[known, "easting"] = east
        table.loc[known, "northing"] = north
        log.append("Longitude and latitude were changed to UTM.")
    return table


def _read_named(
    source: Any,
    columns: Mapping[str, str] | None,
    log: list[str],
) -> pd.DataFrame:
    """Read a table and give their WATex names to a few columns."""
    frame, notes = read_table(source)
    # The names given for the other table are not an error here.
    given = {k: v for k, v in (columns or {}).items() if k in frame}
    found, renamed = find_columns(
        frame,
        [],
        ["site", "flow", *_PLACE, "longitude", "latitude"],
        columns=given,
    )
    log += [*notes, *renamed]
    frame = frame.rename(columns={v: k for k, v in found.items()})
    if "site" not in frame:
        frame.insert(0, "site", _names_of_rows(source, len(frame)))
    twice = frame["site"].duplicated()
    if twice.any():
        raise SurveyError(
            f"The site {frame['site'][twice].iloc[0]!r} is there "
            "twice. Each site needs its own name."
        )
    return _to_metres(frame.set_index("site"), log)


def _names_of_rows(source: Any, n_rows: int) -> Any:
    """Return the text index of a table, or numbers from 1."""
    if isinstance(source, pd.DataFrame):
        names = source.index[~source.isna().all(axis=1)]
        if names.inferred_type == "string":
            return names
    return np.arange(1, n_rows + 1)


def _measure(site: str, surveys: Any) -> Iterable[BaseSurveyModel]:
    """Fit the files of a site. Fitted objects stay as they are."""
    if not isinstance(surveys, Mapping):
        return surveys
    out = []
    for kind, data in surveys.items():
        try:
            method = make_step(kind, method=True)
        except ValidationError as error:
            raise ValidationError(
                f"Site {site!r}: unknown survey {kind!r}. {error}"
            ) from error
        fitted = isinstance(data, BaseSurveyModel)
        out.append(data if fitted else method.fit(data))
    return out


def _join(
    table: pd.DataFrame,
    boreholes: Any,
    columns: Mapping[str, str] | None,
    log: list[str],
) -> pd.DataFrame:
    """Add the results of the boreholes to their surveys."""
    results = _read_named(boreholes, columns, log)
    if "flow" not in results:
        raise SurveyError(
            "The table of boreholes has no column flow. Name it with "
            "columns={'your column': 'flow'}."
        )
    # The survey has priority when both tables have a column.
    new = [c for c in results if c not in table or c == "flow"]
    out = table.drop(columns="flow", errors="ignore").join(
        results[new], how="inner"
    )
    if out.empty:
        raise SurveyError(
            "No site has the same name in the two tables. For "
            f"example {table.index[0]!r} and {results.index[0]!r}."
        )
    lost = len(table) - len(out), len(results) - len(out)
    if any(lost):
        log.append(
            f"{lost[0]} surveyed site(s) have no borehole and "
            f"{lost[1]} borehole(s) have no survey. They were left "
            "out."
        )
    kept = ("flow", *_PLACE, "longitude", "latitude")
    extra = [c for c in new if c not in kept]
    if extra:
        # They are often measured in the borehole: level, depth...
        out = out.drop(columns=extra)
        log.append(
            f"{', '.join(map(str, extra))} of the boreholes were not "
            "used, because a new site does not have them."
        )
    return out
