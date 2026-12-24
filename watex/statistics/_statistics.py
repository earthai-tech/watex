from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..base import BaseSurveyModel
from ..compat.sklearn import StrOptions
from ..decorators import with_docs
from ..exceptions import ValidationError
from ..processing import DataProcessor
from ..processing._work import KINDS, Work
from ..utils.validation import check_option

# Each module adds its tables and figures to the list.
from . import _values  # noqa: F401
from ._registry import GROUPS, VIEWS, View

if TYPE_CHECKING:
    from matplotlib.axes import Axes


@with_docs(SHARED_DOCS)
class DataStatistics(BaseSurveyModel):
    """Measure the quality of field data with tables and figures.

    Parameters
    ----------
    kind : str, optional
        Kind of data, as in :class:`~watex.DataProcessor`. By
        default, WATex finds it.
    %(verbose)s

    Attributes
    ----------
    n_data_ : int
        Measurements that are used.
    n_rejected_ : int
        Measurements that are not.
    summary_ : DataFrame
        Median, spread and limits of each value.

    Examples
    --------
    >>> import watex as wx
    >>> line = wx.datasets.load_gbalo(line=3)
    >>> stats = wx.DataStatistics().fit(line)
    >>> stats.n_data_
    15
    >>> stats.table("summary").index.tolist()
    ['resistivity']
    """

    _kind = "Data statistics"
    _results: ClassVar[dict[str, str]] = {
        "n_data": "",
        "n_rejected": "",
    }

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "kind": [StrOptions(set(KINDS)), None],
    }

    def __init__(
        self,
        *,
        kind: str | None = None,
        verbose: int | bool | None = None,
    ) -> None:
        self.kind = kind
        self.verbose = verbose

    def fit(self, data: Any, y: Any = None) -> DataStatistics:
        """Read the data.

        Parameters
        ----------
        data : DataProcessor, DataFrame, path or survey
            A processor gives the state after its last step.
            Otherwise, what :class:`~watex.DataProcessor` reads.
        y : None
            Not used.
        """
        if not isinstance(data, DataProcessor | Work):
            data = DataProcessor(kind=self.kind).fit(data)
        if isinstance(data, DataProcessor):
            data = data.work_
        self._work = data
        self.n_data_ = int(data.use.sum())
        self.n_rejected_ = int((~data.use).sum())
        self.summary_ = self._run("summary", "table", {})
        return self._finish([])

    def _find(
        self, name: str, makes: str, options: Mapping[str, Any]
    ) -> tuple[View, dict[str, Any]]:
        fitting = [
            one.name
            for one in VIEWS.values()
            if one.makes == makes and one.fits(self._work)
        ]
        check_option(name, fitting, makes)
        return VIEWS[name], VIEWS[name].check(options)

    def _run(
        self, name: str, makes: str, options: Mapping[str, Any]
    ) -> Any:
        one, chosen = self._find(name, makes, options)
        return one.run(self._work, **chosen)

    def table(
        self, name: str = "summary", **options: Any
    ) -> pd.DataFrame:
        """Return one of the tables of :meth:`available`."""
        self._check_fitted()
        return self._run(name, "table", options)

    @with_docs(SHARED_DOCS)
    def plot(
        self,
        name: str = "histogram",
        axes: Axes | Sequence[Axes] | None = None,
        **options: Any,
    ) -> list[Axes]:
        """Draw one of the figures of :meth:`available`.

        Parameters
        ----------
        name : str, default="histogram"
        axes : matplotlib Axes or sequence of them, optional
            As many as the figure needs.
        **options
            Options of the figure.

        Returns
        -------
        list of matplotlib Axes
        """
        self._check_fitted()
        one, chosen = self._find(name, "figure", options)
        if axes is None:
            import matplotlib.pyplot as plt

            size = (min(5.5 * one.panels + 1.5, 16), 4.8)
            _, axes = plt.subplots(
                1, one.panels, figsize=size, layout="constrained"
            )
        panels = list(np.ravel(np.asarray(axes, dtype=object)))
        if len(panels) != one.panels:
            raise ValidationError(
                f"{name!r} needs {one.panels} axes, got {len(panels)}."
            )
        given = panels if one.panels > 1 else panels[0]
        one.run(self._work, given, **chosen)
        return panels

    def available(self) -> pd.DataFrame:
        """Return the tables and figures for these data."""
        self._check_fitted()
        found = [v for v in VIEWS.values() if v.fits(self._work)]
        found.sort(key=lambda one: GROUPS.index(one.group))
        return pd.DataFrame(
            {
                "name": [one.name for one in found],
                "makes": [one.makes for one in found],
                "group": [one.group for one in found],
                "title": [one.title for one in found],
                "options": [
                    {o.name: o.default for o in one.options}
                    for one in found
                ],
                "use": [one.tip for one in found],
            }
        ).set_index("name")
