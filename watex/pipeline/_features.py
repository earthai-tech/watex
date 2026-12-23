from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from sklearn.base import TransformerMixin, clone
from sklearn.utils.parallel import Parallel, delayed

from ..api.docs import SHARED_DOCS
from ..api.progress import current_tracker, tracked
from ..api.typing import NDArray
from ..base import BaseSurveyModel
from ..compat.sklearn import JOBS, YES_NO, StrOptions
from ..decorators import with_docs
from ..exceptions import (
    NotFittedError,
    SurveyError,
    ValidationError,
    WatexWarning,
)
from ..learning import collect_features
from ._named import NamedParts
from ._plugins import make_step, show_plugins


@with_docs(SHARED_DOCS)
class SurveyFeatures(TransformerMixin, NamedParts):
    """Turn the surveys of many sites into a table for a model.

    It is the first step of a scikit-learn pipeline that starts from
    field files. Each site is measured alone, so nothing passes from a
    site to another one.

    Parameters
    ----------
    methods : dict, optional
        The method of each column of surveys: a name such as
        ``"erp"``, an object such as ``VerticalSounding(n_layers=4)``,
        or a :class:`~watex.SurveyPipeline`. By default, a column with
        the name of a method, such as ``erp`` or ``ves``, holds its
        surveys. See :func:`~watex.show_plugins`.
    prefix : bool, default=False
        Write the name of the column before each feature, such as
        ``ves_ohmic_ratio``. Needed when two columns have the same
        method.
    on_error : {"raise", "skip"}, default="raise"
        ``"skip"`` leaves out the surveys that cannot be read, with a
        warning. Their features are missing.
    n_jobs : int, optional
        Number of surveys measured at the same time. -1 uses all the
        processors. One by default.
    %(verbose)s

    Attributes
    ----------
    methods_ : dict
        The method of each column of surveys.
    feature_names_out_ : ndarray of str
        Columns of the result.

    See Also
    --------
    SurveyPipeline : Prepare each survey before its method.
    collect_features : Join surveys that are already fitted.

    Notes
    -----
    To compare several models, measure the surveys once with
    ``measure`` and give its result to all of them.

    Examples
    --------
    >>> import pandas as pd
    >>> import watex as wx
    >>> lines = [wx.datasets.load_gbalo(line=i) for i in (1, 2, 3)]
    >>> sites = pd.DataFrame(
    ...     {"erp": lines, "rock": ["granite", "schist", "granite"]},
    ...     index=["S1", "S2", "S3"],
    ... )
    >>> table = wx.SurveyFeatures().fit_transform(sites)
    >>> table[["rock", "power", "shape"]]
           rock  power shape
    S1  granite   50.0     C
    S2   schist   40.0     V
    S3  granite   40.0     V
    """

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "methods": "no_validation",
        "prefix": YES_NO,
        "on_error": [StrOptions(["raise", "skip"])],
        "n_jobs": JOBS,
    }

    def __init__(
        self,
        methods: Mapping[str, Any] | None = None,
        *,
        prefix: bool = False,
        on_error: str = "raise",
        n_jobs: int | None = None,
        verbose: int | bool | None = None,
    ) -> None:
        self.methods = methods
        self.prefix = prefix
        self.on_error = on_error
        self.n_jobs = n_jobs
        self.verbose = verbose

    def _parts(self) -> dict[str, Any]:
        methods = self.methods
        if methods is None:
            return {}
        if not isinstance(methods, Mapping) or not methods:
            raise ValidationError(
                "`methods` must be a dict with the method of each "
                f"column, such as {{'line': 'erp'}}. Got {methods!r}."
            )
        return dict(methods)

    def _set_parts(self, parts: dict[str, Any]) -> None:
        self.methods = parts

    def fit(self, X: Any, y: Any = None) -> SurveyFeatures:
        """Measure the surveys to know which features they give.

        Parameters
        ----------
        X : DataFrame or dict
            One row for each site. A column of surveys holds files,
            tables or fitted objects, and is empty where a site has no
            survey. The other columns, such as the geology, are kept
            as features. The column ``site``, if there is one, gives
            the names. A dict is written
            ``{"S1": {"erp": "s1.csv", "ves": "s1_ves.csv"}}``.
        y : ignored
        """
        self.fit_transform(X, y)
        return self

    @tracked
    def fit_transform(self, X: Any, y: Any = None) -> pd.DataFrame:
        """Measure the surveys and return the table of features."""
        sites = _as_table(X)
        self.methods_ = self._choose(sites)
        measured = self._measure(sites, self.methods_)
        if measured[list(self.methods_)].isna().all(axis=None):
            raise SurveyError(
                "No survey could be measured, so there is nothing to "
                "learn from. Check the files."
            )
        table = self._join(measured)
        self.feature_names_out_ = np.array(table.columns, dtype=object)
        self._text = [
            c
            for c in table
            if not pd.api.types.is_numeric_dtype(table[c])
        ]
        return table

    @tracked
    def transform(self, X: Any) -> pd.DataFrame:
        """Return the table of features of new sites.

        It has the same columns as the one of ``fit``. A feature that
        no new site has is missing.
        """
        self._check_fitted()
        measured = self._measure(_as_table(X), self.methods_)
        table = self._join(measured)
        out = table.reindex(columns=self.feature_names_out_)
        # A column with no value must not look like numbers.
        return out.astype(dict.fromkeys(self._text, object))

    @tracked
    def measure(self, X: Any) -> pd.DataFrame:
        """Return the same table with the fitted objects inside.

        Use it to look at a survey, such as
        ``measured.loc["S1", "erp"].plot()``, and to measure only
        once: ``fit`` and ``transform`` accept this table.

        Parameters
        ----------
        X : DataFrame or dict
            See ``fit``.

        Returns
        -------
        DataFrame
            A place without a survey holds None.
        """
        sites = _as_table(X)
        return self._measure(sites, self._choose(sites))

    def get_feature_names_out(
        self, input_features: Any = None
    ) -> NDArray:
        """Return the names of the columns of the result."""
        self._check_fitted()
        return self.feature_names_out_

    def __sklearn_is_fitted__(self) -> bool:
        return hasattr(self, "feature_names_out_")

    def _check_fitted(self) -> None:
        if not self.__sklearn_is_fitted__():
            raise NotFittedError(
                "This SurveyFeatures is not fitted yet. Call `fit` "
                "with your sites first."
            )

    def _choose(self, sites: pd.DataFrame) -> dict[str, Any]:
        """Return the method of each column of surveys."""
        parts = self._parts()
        if not parts:
            names = show_plugins("method").index
            parts = {c: c for c in sites if c in names}
        if not parts:
            raise ValidationError(
                "No column has the name of a method. Columns are: "
                f"{', '.join(map(str, sites))}. Name the method of a "
                "column with methods={'your column': 'erp'}."
            )
        _check_columns(parts, sites)
        return {
            name: make_step(part, method=True)
            for name, part in parts.items()
        }

    def _measure(
        self, sites: pd.DataFrame, methods: Mapping[str, Any]
    ) -> pd.DataFrame:
        _check_columns(methods, sites)
        out = sites.copy()
        failed: list[str] = []
        for name, method in methods.items():
            cells = list(sites[name])
            # One result at a time, so that the bar moves.
            done = Parallel(n_jobs=self.n_jobs, return_as="generator")(
                delayed(_measure_one)(method, cell) for cell in cells
            )
            done = current_tracker().loop(done, name, len(cells))
            column = np.empty(len(cells), dtype=object)
            for i, (survey, error) in enumerate(done):
                column[i] = survey
                if error is None:
                    continue
                message = f"Site {sites.index[i]!r}, {name!r}: {error}"
                if self.on_error == "raise":
                    raise SurveyError(
                        f"{message} Use on_error='skip' to go on "
                        "without the surveys that fail."
                    ) from error
                failed.append(message)
            out[name] = pd.Series(
                column, index=sites.index, dtype=object
            )
        if failed:
            warnings.warn(
                f"{len(failed)} survey(s) were left out. "
                + " ".join(failed),
                WatexWarning,
                stacklevel=4,
            )
        return out

    def _join(self, measured: pd.DataFrame) -> pd.DataFrame:
        """Put the features of all the surveys side by side."""
        # Rows are counted, because two sites can have one name.
        kept = measured.drop(columns=list(self.methods_))
        kept = kept.reset_index(drop=True)
        places: dict[str, pd.Series] = {}
        for name in self.methods_:
            surveys = {
                i: s
                for i, s in enumerate(measured[name])
                if s is not None
            }
            if not surveys:
                continue
            part = collect_features(surveys)
            where = {
                c
                for s in surveys.values()
                for c in getattr(s, "coordinates_", {})
            }
            for c in where & set(part):
                column = part.pop(c).reindex(kept.index)
                # Several surveys of a site are at nearly one place.
                places[c] = (
                    places[c].fillna(column) if c in places else column
                )
            if self.prefix:
                part = part.add_prefix(f"{name}_")
            twice = [c for c in part if c in kept]
            if twice:
                raise ValidationError(
                    f"The column {twice[0]!r} would be there twice. "
                    "Use prefix=True to write the name of the survey "
                    "before its features."
                )
            kept = kept.join(part)
        # The positions that you give are kept.
        for c in sorted(set(places) - set(kept)):
            kept[c] = places[c]
        return kept.set_axis(measured.index)


def _as_table(X: Any) -> pd.DataFrame:
    if isinstance(X, Mapping):
        wrong = [k for k, v in X.items() if not isinstance(v, Mapping)]
        if not X or wrong:
            raise ValidationError(
                "Give the surveys of each site by name, such as "
                "{'S1': {'erp': 's1.csv'}}."
            )
        columns = list(dict.fromkeys(c for v in X.values() for c in v))
        return pd.DataFrame(
            {
                c: pd.Series(
                    [v.get(c) for v in X.values()], dtype=object
                )
                for c in columns
            }
        ).set_axis(list(X))
    if not isinstance(X, pd.DataFrame):
        raise ValidationError(
            "Give a DataFrame with one row for each site, or a dict. "
            f"Got {type(X).__name__}."
        )
    if X.empty:
        raise SurveyError("The table has no sites.")
    return X.set_index("site") if "site" in X else X


def _check_columns(
    methods: Mapping[str, Any], sites: pd.DataFrame
) -> None:
    absent = [n for n in methods if n not in sites]
    if absent:
        raise SurveyError(
            f"The column of surveys {absent[0]!r} is not in the "
            f"table. Columns are: {', '.join(map(str, sites))}."
        )


def _measure_one(
    method: BaseSurveyModel, data: Any
) -> tuple[BaseSurveyModel | None, Exception | None]:
    """Return the fitted survey, or the reason why there is none."""
    if data is None or (
        pd.api.types.is_scalar(data) and pd.isna(data)
    ):
        return None, None
    try:
        if isinstance(data, BaseSurveyModel):
            data._check_fitted()
            return data, None
        return clone(method).fit(data), None
    except Exception as error:
        return None, error
