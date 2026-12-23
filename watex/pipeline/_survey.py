from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from os import PathLike
from typing import Any, ClassVar

import pandas as pd
from sklearn.base import clone

from ..api.docs import SHARED_DOCS
from ..api.progress import current_tracker
from ..api.result import Result
from ..base import BaseSurveyModel
from ..decorators import with_docs
from ..exceptions import NotFittedError, ValidationError
from ._named import NamedParts
from ._plugins import make_step

# A step can not take the name of an option.
_OPTIONS = ("steps", "reader", "verbose")


@with_docs(SHARED_DOCS)
class SurveyPipeline(NamedParts, BaseSurveyModel):
    """Prepare a survey, then apply a method to it.

    The steps run in order. The last one is the method, such as ERP or
    ERT. After ``fit``, the pipeline has the results, ``plot`` and the
    other functions of its method, so it can replace it everywhere.

    Parameters
    ----------
    steps : list
        Each step is one of these:

        - a function that takes the data and returns the new data,
        - an object with ``transform``,
        - a name listed by :func:`~watex.show_plugins`,
        - a pair ``(your name, step)``.

        The last one is a method: a name such as ``"erp"``, or an
        object such as ``ResistivityProfiling()``.
    reader : "auto", function or None, default="auto"
        How to read a file before the first step. ``"auto"`` reads it
        as the method does, so the steps get the column names of
        WATex. Give your own function for another file format. With
        None, the first step gets what you give to ``fit``.
    %(verbose)s

    Attributes
    ----------
    method_ : object
        The fitted method. Its results are also results of the
        pipeline: ``pipeline.station_`` is ``method_.station_``.
    steps_ : dict
        The steps that ran before the method.
    fit_log_ : list of str
        What each step changed, then what the method decided.

    See Also
    --------
    SurveyFeatures : Do it at many sites, to learn from them.
    register_plugin : Give a name to your own step.

    Examples
    --------
    >>> import watex as wx
    >>> def cut_peaks(profile):
    ...     profile["resistivity"] = profile["resistivity"].clip(
    ...         upper=1500
    ...     )
    ...     return profile
    >>> line = wx.datasets.load_gbalo(line=3)
    >>> pipeline = wx.SurveyPipeline([cut_peaks, "erp"]).fit(line)
    >>> pipeline.station_, pipeline.shape_
    (360.0, 'V')

    Change an option of a step:

    >>> pipeline = pipeline.set_params(erp__constraints=[360])
    >>> pipeline.fit(line).station_
    320.0
    """

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "steps": "no_validation",
        "reader": "no_validation",
    }

    def __init__(
        self,
        steps: Sequence[Any],
        *,
        reader: str | Callable[..., Any] | None = "auto",
        verbose: int | bool | None = None,
    ) -> None:
        self.steps = steps
        self.reader = reader
        self.verbose = verbose

    def _parts(self) -> dict[str, Any]:
        steps = self.steps
        if isinstance(steps, str) or not isinstance(steps, Sequence):
            raise ValidationError(
                "`steps` must be a list that ends with a method, such "
                f"as [my_step, 'erp']. Got {steps!r}."
            )
        if not steps:
            raise ValidationError(
                "`steps` is empty. It needs at least a method, such "
                "as ['erp']."
            )
        parts: dict[str, Any] = {}
        for step in steps:
            if isinstance(step, tuple):
                if len(step) != 2 or not isinstance(step[0], str):
                    raise ValidationError(
                        "A step with a name is a pair (name, step). "
                        f"Got {step!r}."
                    )
                name, part = step
                if name in parts:
                    raise ValidationError(
                        f"Two steps have the name {name!r}."
                    )
            else:
                name, part = _name_of(step, parts), step
            if "__" in name or name in _OPTIONS:
                raise ValidationError(
                    f"{name!r} cannot be the name of a step. Give "
                    "another one with (name, step)."
                )
            parts[name] = part
        return parts

    def _set_parts(self, parts: dict[str, Any]) -> None:
        self.steps = list(parts.items())

    def fit(self, data: Any, **options: Any) -> SurveyPipeline:
        """Run the steps and the method on one survey.

        Parameters
        ----------
        data : str, path-like, DataFrame or survey
            What the method accepts, or what your ``reader`` reads.
        **options
            Options of the ``fit`` of the method, such as ``columns``,
            ``sheet`` or ``pumping_rate``. Those that the reader knows
            go to it.

        Returns
        -------
        SurveyPipeline
            The fitted object.
        """
        *first, (last, method) = self._parts().items()
        # Unknown names stop the work before it starts.
        steps = {n: _fresh(make_step(s)) for n, s in first}
        wrong = [
            n
            for n, s in steps.items()
            if isinstance(s, BaseSurveyModel)
        ]
        if wrong:
            raise ValidationError(
                f"The method {wrong[0]!r} must be the last step. Use "
                "one pipeline for each method."
            )
        method = _fresh(make_step(method, method=True))

        log: list[str] = []
        if steps or self.reader != "auto":
            data = self._read(data, method, options, log)
        for name, step in steps.items():
            before = _size(data)
            # A step must not change the table of the user.
            if isinstance(data, pd.DataFrame):
                data = data.copy()
            with current_tracker().stage(name):
                data = apply_step(name, step, data)
            after = _size(data)
            if before is not None and before != after:
                log.append(
                    f"Step {name!r} changed the data from {before} to "
                    f"{after} rows."
                    if after is not None
                    else f"Step {name!r} made a {type(data).__name__}."
                )
            else:
                log.append(f"Step {name!r} was applied.")
        method.fit(data, **options)
        self.steps_ = steps
        self.method_ = method
        # A survey carries its own log, which the method repeats.
        log += method.fit_log_
        self.fit_log_ = list(dict.fromkeys(log))
        return self

    def _read(
        self,
        data: Any,
        method: BaseSurveyModel,
        options: dict[str, Any],
        log: list[str],
    ) -> Any:
        """Read a file or a table, with the options for the reader."""
        reader = self.reader
        if reader == "auto":
            reader = type(method)._reader
            if reader is None or not _is_source(data):
                return data
        elif reader is None:
            return data
        elif not callable(reader):
            raise ValidationError(
                "`reader` must be 'auto', a function such as "
                f"read_erp, or None. Got {reader!r}."
            )
        known = inspect.signature(reader).parameters
        chosen = {
            k: options.pop(k) for k in list(options) if k in known
        }
        out = reader(data, **chosen)
        if out is None:
            raise ValidationError("The reader returned nothing.")
        if isinstance(out, pd.DataFrame):
            log += out.attrs.get("log", [])
        else:
            log += getattr(out, "log", [])
        return out

    def __getattr__(self, name: str) -> Any:
        # Reached only when normal lookup fails.
        if name.startswith("_"):
            raise AttributeError(name)
        if "method_" in vars(self):
            return getattr(self.method_, name)
        if name.endswith("_"):
            raise NotFittedError(
                f"`{name}` is available after `fit`. Call `fit` on "
                "this SurveyPipeline first."
            )
        raise AttributeError(
            f"SurveyPipeline has no {name!r}. The functions of its "
            "method are available after `fit`."
        )

    def __dir__(self) -> list[str]:
        method = vars(self).get("method_")
        return sorted({*super().__dir__(), *dir(method)})

    def summary(self) -> Result:
        """Return the results of the method with their units."""
        self._check_fitted()
        result = self.method_.summary()
        notes = {"note": " ".join(self.fit_log_)}
        return Result(
            result.kind,
            result,
            units=result.units,
            metadata={
                **result.metadata,
                **(notes if self.fit_log_ else {}),
            },
        )

    def to_frame(self) -> pd.DataFrame:
        """Return the results of the method as one row."""
        self._check_fitted()
        return self.method_.to_frame()


def _name_of(step: Any, taken: Mapping[str, Any]) -> str:
    """Name a step after its class or function."""
    if isinstance(step, str):
        name = step
    else:
        # The function inside a partial.
        inside = getattr(step, "func", step)
        name = getattr(inside, "__name__", type(step).__name__)
        name = name.strip("<>_").lower()
    new, i = name, 1
    while new in taken:
        i += 1
        new = f"{name}_{i}"
    return new


def _fresh(step: Any) -> Any:
    """Copy an object with options, so that yours does not change."""
    return clone(step) if hasattr(step, "get_params") else step


def apply_step(name: str, step: Any, data: Any) -> Any:
    """Return the new data that a function or an object makes."""
    if hasattr(step, "fit_transform"):
        out = step.fit_transform(data)
    elif hasattr(step, "transform"):
        out = step.transform(data)
    else:
        out = step(data)
    if out is None:
        raise ValidationError(
            f"The step {name!r} returned nothing. It must return the "
            "new data."
        )
    return out


def _size(data: Any) -> int | None:
    return len(data) if isinstance(data, pd.DataFrame) else None


def _is_source(data: Any) -> bool:
    """Tell files and tables from objects that are already read."""
    if isinstance(data, Mapping):
        data = list(data.values())
    if isinstance(data, (list, tuple)):
        return bool(data) and all(
            isinstance(d, (str, PathLike)) for d in data
        )
    return isinstance(data, (str, PathLike, pd.DataFrame))
