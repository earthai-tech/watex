from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from ..api.progress import Tracked
from ..api.result import Result
from ..exceptions import NotFittedError

__all__ = ["BaseSurveyModel"]

logger = logging.getLogger("watex")


class BaseSurveyModel(Tracked, BaseEstimator):
    """Base of methods that read one survey: ERP, VES, pumping test.

    A subclass sets ``_kind`` and ``_results``, stores its constructor
    arguments unchanged, and ends ``fit`` with ``return
    self._finish(log)``. It can also set ``_reader``, the function that
    reads its files, so that a pipeline can prepare the data first.
    With an option ``verbose``, its ``fit`` is followed.

    Attributes
    ----------
    fit_log_ : list of str
        What WATex decided for the user, such as a renamed column.
    """

    _kind: ClassVar[str] = ""
    #: Result name without its final underscore, and its SI unit or "".
    _results: ClassVar[dict[str, str]] = {}
    #: Function that reads the files, inside ``staticmethod``.
    _reader: ClassVar[Callable[..., Any] | None] = None

    def _finish(self, log: list[str]):
        """Mark the object as fitted and publish its log."""
        missing = [
            n for n in self._results if not hasattr(self, f"{n}_")
        ]
        if missing:
            raise RuntimeError(
                f"{type(self).__name__}.fit did not set {missing}"
            )
        self.fit_log_ = list(log)
        for message in log:
            logger.info("%s: %s", type(self).__name__, message)
        return self

    def __sklearn_is_fitted__(self) -> bool:
        return hasattr(self, "fit_log_")

    def _check_fitted(self) -> None:
        if not self.__sklearn_is_fitted__():
            raise NotFittedError(
                f"This {type(self).__name__} is not fitted yet. "
                "Call `fit` with your data first."
            )

    def __getattr__(self, name: str) -> Any:
        # Reached only when normal lookup fails.
        known = {*type(self)._results, "fit_history"}
        if name.endswith("_") and name[:-1] in known:
            raise NotFittedError(
                f"`{name}` is available after `fit`. "
                f"Call `fit` on this {type(self).__name__} first."
            )
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        )

    def summary(self) -> Result:
        """Return the results with their units."""
        self._check_fitted()
        notes = (
            {"note": " ".join(self.fit_log_)} if self.fit_log_ else {}
        )
        return Result(
            self._kind or type(self).__name__,
            {n: getattr(self, f"{n}_") for n in self._results},
            units={n: u for n, u in self._results.items() if u},
            metadata=notes,
        )

    def to_frame(self) -> pd.DataFrame:
        """Return the results as one row, to join with other sites.

        A result with one value for each layer takes one column for
        each, such as ``resistivity_1``.
        """
        self._check_fitted()
        row = {}
        for name in self._results:
            value = getattr(self, f"{name}_")
            if isinstance(value, np.ndarray):
                row |= {
                    f"{name}_{i}": v for i, v in enumerate(value, 1)
                }
            else:
                row[name] = value
        return pd.DataFrame([row])
