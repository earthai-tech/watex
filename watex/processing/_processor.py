from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..base import BaseSurveyModel
from ..compat.sklearn import StrOptions
from ..decorators import with_docs
from ..exceptions import SurveyError, ValidationError
from ..survey import (
    ElectricalSurvey,
    SpectralSurvey,
    SpreadSpectrumSurvey,
)
from ..utils.validation import find_columns

# Each module adds its steps to the list.
from . import _common, _lines, _points, _spectra  # noqa: F401
from ._work import (
    GROUPS,
    KINDS,
    STEPS,
    Work,
    recordings_table,
    run_step,
    spectral_table,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_SURVEYS = {
    ElectricalSurvey: "line",
    SpectralSurvey: "spectral",
    SpreadSpectrumSurvey: "recordings",
}


@with_docs(SHARED_DOCS)
class DataProcessor(BaseSurveyModel):
    """Correct field data before the inversion, step by step.

    The inversion believes the data. A bad electrode or a wrong
    reading becomes a false body in the ground, so look at the data
    first. Each step says what it changed, and :meth:`undo` takes it
    back. The file is never changed.

    Parameters
    ----------
    steps : sequence, optional
        Steps to run in ``fit``: names, or pairs of a name and its
        options, such as ``[("limits", {"low": 5}), "repeats"]``.
        :meth:`recipe` gives the ones that you chose by hand, to do
        the same on another line.
    kind : str, optional
        ``"sounding"``, ``"profile"``, ``"line"`` (ERT and IP),
        ``"spectral"`` (SIP) or ``"recordings"`` (SSIP). By default,
        WATex finds it from the data.
    %(verbose)s

    Attributes
    ----------
    data_ : DataFrame or survey
        The data to give to the method: only what is still used.
    table_ : DataFrame
        All the measurements, with ``use``: False for a rejected one.
    history_ : DataFrame
        One row for each step: ``step``, ``options``, ``rejected``,
        ``changed`` and ``note``.
    work_ : Work
        The same as the steps read it, for a plug-in.
    first_ : Work
        The data before the first step.
    n_data_ : int
        Measurements that are used.
    n_rejected_ : int
        Measurements that are not.
    fit_log_ : list of str
        What each step did.

    Examples
    --------
    >>> import pandas as pd
    >>> import watex as wx
    >>> field = pd.DataFrame(
    ...     {
    ...         "ab2": [1, 2, 3, 3, 5, 8],
    ...         "mn2": [0.4] * 6,
    ...         "resistivity": [90, 80, 70, 72, 60, 6000],
    ...     }
    ... )
    >>> work = wx.DataProcessor().fit(field)
    >>> _ = work.apply("repeats").apply("limits", high=1000)
    >>> work.n_data_, work.n_rejected_
    (4, 1)
    >>> _ = work.undo()
    >>> work.n_data_
    5
    """

    _kind = "Data processing"
    _results: ClassVar[dict[str, str]] = {
        "n_data": "",
        "n_rejected": "",
    }

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "steps": "no_validation",
        "kind": [StrOptions(set(KINDS)), None],
    }

    def __init__(
        self,
        steps: Sequence[Any] | None = None,
        *,
        kind: str | None = None,
        verbose: int | bool | None = None,
    ) -> None:
        self.steps = steps
        self.kind = kind
        self.verbose = verbose

    def fit(self, data: Any, y: Any = None) -> DataProcessor:
        """Read the data, and run ``steps``.

        Parameters
        ----------
        data : DataFrame, path or survey
            What the methods read: a table or a file of a sounding, a
            profile or a line, or an object of ``read_ert``,
            ``read_sip`` or ``read_srs``.
        y : None
            Not used.
        """
        steps = [_read_step(one) for one in self.steps or ()]
        self._states = [_start(data, self.kind)]
        self._done: list[tuple[str, dict[str, Any], str]] = []
        self._undone: list[tuple[str, dict[str, Any]]] = []
        for name, options in steps:
            self._add(name, options)
        return self._publish()

    def _add(self, name: str, options: Mapping[str, Any]) -> None:
        work, chosen, note = run_step(self._states[-1], name, options)
        self._states.append(work)
        self._done.append((name, chosen, note))

    def _publish(self) -> DataProcessor:
        use = self._states[-1].use
        self.n_data_ = int(use.sum())
        self.n_rejected_ = int((~use).sum())
        return self._finish([note for *_, note in self._done])

    def apply(self, step: str, **options: Any) -> DataProcessor:
        """Do one more step.

        Parameters
        ----------
        step : str
            A name of :meth:`available`.
        **options
            Options of the step.
        """
        self._check_fitted()
        self._add(step, options)
        self._undone.clear()
        return self._publish()

    def preview(self, step: str, **options: Any) -> Work:
        """Return what a step would give, without doing it.

        The result has ``table``, with ``use``, and ``note``.
        """
        self._check_fitted()
        return run_step(self._states[-1], step, options)[0]

    def undo(self) -> DataProcessor:
        """Take the last step back."""
        self._check_fitted()
        if not self._done:
            raise ValidationError("There is no step to undo.")
        name, options, _ = self._done.pop()
        self._states.pop()
        self._undone.append((name, options))
        return self._publish()

    def redo(self) -> DataProcessor:
        """Do again the last step that was taken back."""
        self._check_fitted()
        if not self._undone:
            raise ValidationError("There is no step to do again.")
        self._add(*self._undone[-1])
        self._undone.pop()
        return self._publish()

    def reset(self) -> DataProcessor:
        """Return to the data of the file. ``redo`` still works."""
        while self._done:
            self.undo()
        return self

    @property
    def can_redo(self) -> bool:
        """Whether :meth:`redo` has something to do."""
        return bool(getattr(self, "_undone", None))

    def recipe(
        self, *, by_hand: bool = False
    ) -> list[tuple[str, dict[str, Any]]]:
        """Return the steps, to give them to another processor.

        Parameters
        ----------
        by_hand : bool, default=False
            Keep the changes made by hand too. They have row numbers,
            which mean something else on another line, so this is only
            to do the same work again on the same file.
        """
        self._check_fitted()
        return [
            (name, dict(options))
            for name, options, _ in self._done
            if by_hand or not STEPS[name].hidden
        ]

    def available(self) -> pd.DataFrame:
        """Return the steps that these data can take."""
        self._check_fitted()
        found = [
            one
            for one in STEPS.values()
            if one.fits(self._states[-1]) and not one.hidden
        ]
        found.sort(key=lambda one: GROUPS.index(one.group))
        return pd.DataFrame(
            {
                "step": [one.name for one in found],
                "group": [one.group for one in found],
                "title": [one.title for one in found],
                "options": [
                    {o.name: o.default for o in one.options}
                    for one in found
                ],
                "use": [one.tip for one in found],
            }
        ).set_index("step")

    @property
    def data_(self) -> Any:
        self._check_fitted()
        return self._states[-1].build()

    @property
    def work_(self) -> Work:
        """All the parts of the data, as the steps see them."""
        self._check_fitted()
        return self._states[-1].copy()

    @property
    def first_(self) -> Work:
        """The data before the first step."""
        self._check_fitted()
        return self._states[0].copy()

    @property
    def table_(self) -> pd.DataFrame:
        self._check_fitted()
        return self._states[-1].table.copy()

    @property
    def history_(self) -> pd.DataFrame:
        self._check_fitted()
        rows = []
        pairs = zip(self._states, self._states[1:], strict=False)
        for (name, options, note), (old, new) in zip(
            self._done, pairs, strict=True
        ):
            rows.append(
                {
                    "step": name,
                    "options": options,
                    "rejected": int(old.use.sum() - new.use.sum()),
                    "changed": count_changes(old, new),
                    "note": note,
                }
            )
        names = ["step", "options", "rejected", "changed", "note"]
        return pd.DataFrame(rows, columns=names)

    @with_docs(SHARED_DOCS)
    def plot(
        self,
        kind: str = "resistivity",
        axes: Axes | Sequence[Axes] | None = None,
        *,
        frequency: float | None = None,
    ) -> list[Axes]:
        """Draw the data before and after the steps.

        Parameters
        ----------
        kind : str, default="resistivity"
            Column to draw, for a line: also ``"phase"`` or
            ``"chargeability"``.
        axes : matplotlib Axes or sequence of them, optional
            One for a sounding or a profile, two for a line.
        frequency : float, optional
            For SIP, draw the nearest frequency (Hz). By default, the
            resistivity is the one at the middle frequency, and the
            phase is the median of all.

        Returns
        -------
        list of matplotlib Axes
        """
        from ._compare import plot_changes

        self._check_fitted()
        return plot_changes(
            self._states[0], self._states[-1], kind, axes, frequency
        )


def count_changes(before: Work, after: Work) -> int:
    """Return how many rows have another value."""
    old, new = before.table, after.table
    if len(old) != len(new):
        return abs(len(old) - len(new))
    out = np.zeros(len(old), dtype=bool)
    for name in new.columns.difference(["use"]):
        if name not in old:
            return len(new)
        a, b = old[name].to_numpy(), new[name].to_numpy()
        if a.dtype.kind in "biuf" and b.dtype.kind in "biuf":
            out |= ~np.isclose(a, b, rtol=1e-9, equal_nan=True)
    for name in set(after.spectra or ()) - {"frequency"}:
        a, b = (w.spectra[name] for w in (before, after))
        if a.shape != b.shape:
            return len(new)
        out |= ~np.isclose(a, b, rtol=1e-9).all(axis=1)
    return int(out.sum())


def _read_step(one: Any) -> tuple[str, dict[str, Any]]:
    if isinstance(one, str):
        return one, {}
    good = isinstance(one, Sequence) and len(one) == 2
    if not good or not isinstance(one[1], Mapping):
        raise ValidationError(
            "`steps` must hold names, or pairs such as "
            f"('limits', {{'low': 5}}), got {one!r}."
        )
    return str(one[0]), dict(one[1])


def _start(data: Any, kind: str | None) -> Work:
    """Read the data of the person."""
    if isinstance(data, Work):
        return data.copy()
    for cls, name in _SURVEYS.items():
        if isinstance(data, cls):
            if kind not in (None, name):
                raise ValidationError(
                    f"`kind` is {kind!r}, but the data are "
                    f"{KINDS[name]!r}. Leave `kind` out."
                )
            return from_survey(data, name)
    from .. import io

    if kind is None:
        kind = _guess_kind(data)
    if kind == "sounding":
        table = io.read_ves(data)
        if "mn2" not in table:
            table["mn2"] = np.nan
        table = table[["ab2", "mn2", "resistivity"]]
    elif kind == "profile":
        table = io.read_erp(data, keep_repeats=True)
    elif kind == "line":
        return from_survey(io.read_ert(data), kind)
    else:
        read = "read_sip" if kind == "spectral" else "read_srs"
        raise SurveyError(
            f"Read these data first: wx.DataProcessor().fit("
            f"wx.{read}(...))."
        )
    table = table.reset_index(drop=True)
    return Work(kind, table.assign(use=True))


def from_survey(survey: Any, kind: str | None = None) -> Work:
    """Return a line that was read, as the steps need it."""
    if kind is None:
        kind = _SURVEYS[type(survey)]
    options: dict[str, Any] = {"log": list(survey.log)}
    if kind == "line":
        table = survey.to_frame()
        options["topography"] = survey.topography
        options["frequency"] = survey.frequency
        options["known"] = survey.known
        options["coordinates"] = survey.coordinates
    elif kind == "spectral":
        table = spectral_table(survey)
        first = survey.surveys[0]
        options["topography"] = first.topography
        options["known"] = first.known
        options["coordinates"] = first.coordinates
        spectra = {
            "frequency": survey.frequency,
            "resistance": survey.resistance,
            "phase": survey.phase,
        }
        if survey.phase_error is not None:
            spectra["phase_error"] = survey.phase_error
        options["spectra"] = spectra
    else:
        table = recordings_table(survey)
        options["topography"] = survey.topography
        options["recordings"] = survey
    return Work(kind, table.assign(use=True), **options).copy()


def _guess_kind(data: Any) -> str:
    from ..io._table import read_table

    try:
        table, _ = read_table(data)
        names = ["ab2", "station", "resistivity"]
        found, _ = find_columns(table, [], names)
    except Exception:
        # Files of ERT are not always tables.
        return "line"
    if "ab2" in found:
        return "sounding"
    return "profile" if "station" in found else "line"
