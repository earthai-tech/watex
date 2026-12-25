from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from itertools import combinations
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.registry import Reference, register
from ..api.typing import NDArray, SurveyLike
from ..base import BaseSurveyModel
from ..compat.sklearn import FRACTION, StrOptions
from ..decorators import with_docs
from ..exceptions import SurveyError, WatexWarning
from ..io._table import read_table
from ..utils.ratios import half_step, same_ratio
from ..utils.validation import (
    COLUMN_ALIASES,
    find_column,
    find_columns,
    normalize_name,
    short,
)
from ._groups import _PLACES, _to_numbers
from ._neighbours import distances, find_likeness

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_FEWEST = 10
# Ways to mix the target, to see what chance alone gives.
_MIXED = 199
# Above this number of samples, they are hidden by parts.
_ALONE = 40
_PARTS = 10
# With more hidden values than this, there is nothing to learn.
_MOST_HIDDEN = 0.3
# A second predictor must lower the squared error by this part.
_SECOND = 0.15
# Closest stations hidden with the one that is tested.
_CLOSE = 2


class _Design(NamedTuple):
    """One choice of predictors, ready for many targets."""

    columns: tuple[int, ...]
    middle: NDArray
    scale: NDArray
    basis: NDArray
    leverage: NDArray
    triangle: NDArray


@register(
    "statistics.field_estimate",
    summary="A laboratory value estimated from field measurements",
    reference=Reference(
        authors=("Barber, R. F.", "Candès, E. J.", "Ramdas, A."),
        year=2021,
        title="Predictive inference with the jackknife+",
        journal="The Annals of Statistics",
        volume="49",
        pages="486-507",
        doi="10.1214/20-AOS1965",
    ),
    status="experimental",
    assumptions=(
        "The next samples come from the same water, season and "
        "instruments as those of the file."
    ),
)
@with_docs(SHARED_DOCS)
class FieldEstimator(BaseSurveyModel):
    """Estimate a laboratory value from what a probe measures.

    An analysis of chloride or manganese costs money and weeks. A
    probe gives the conductivity at once. From a first campaign with
    both, WATex learns the relation, says honestly how wrong it is on
    samples that it has not seen, and says when there is nothing to
    learn.

    Parameters
    ----------
    target : str
        Column to estimate, such as ``"Mn"``.
    predictors : list of str, optional
        Columns that you can measure in the field. By default, those
        of a probe that are in the file: conductivity, pH,
        temperature, turbidity, dissolved oxygen, redox, salinity.
    scale : {"log", "linear"}, default="log"
        ``"log"`` suits contents: the error is a factor, and no
        estimate is negative. A predictor with values of zero or less
        stays linear.
    confidence : float, default=0.9
        Part of the new samples that the interval should hold.
    %(random_state)s
    %(verbose)s

    Attributes
    ----------
    predictors_ : list of str
        The one or two columns that were kept. Empty if none helps.
    formula_ : str
        The relation, ready for a spreadsheet.
    skill_ : float
        Part of the variations explained on hidden samples: 1 is
        perfect, and 0 is no better than the usual value.
    p_value_ : float
        Chance to get this skill, or a better one, when no predictor
        says anything.
    error_ : float
        Usual error on hidden samples: a factor with
        ``scale="log"``, so 1.5 is 50 percent more or less, or else
        in the unit of the target.
    candidates_ : DataFrame
        The skill of each choice of ``predictors``, best first. It is
        a little too good, because it also served to choose.
    test_ : DataFrame
        Each sample when it was hidden: ``measured``, ``estimated``,
        ``low`` and ``high``.
    data_ : DataFrame
        The columns that were used.
    fit_log_ : list of str
        What WATex decided, and what to check.

    Notes
    -----
    WATex tries each predictor alone, then by two, and never more:
    few samples cannot support more. The second one must lower the
    squared error by 15 percent. Each sample is hidden in turn,
    and the choice is made again without it, so the choice does not
    flatter the result. With the coordinates of the stations, the two
    closest stations are hidden too.

    The target is then shuffled 199 times, and everything is done
    again. If close stations look alike, the shuffled ones do too. A
    relation is kept only if under 5 percent of these false
    surveys do as well. Otherwise the estimate is the usual value of
    the target, whatever the probe says.

    The interval comes from the errors on hidden samples. It needs no
    normal law, but it needs at least ``confidence / (1 -
    confidence)`` samples: 9 for 0.9 and 19 for 0.95.

    Examples
    --------
    >>> import pandas as pd
    >>> import watex as wx
    >>> survey = pd.DataFrame(
    ...     {
    ...         "EC": [210, 280, 340, 520, 690, 900, 1300, 1800, 2400,
    ...                3100],
    ...         "pH": [6.8, 7.1, 6.6, 7, 6.9, 7.2, 6.7, 7, 6.8, 7.1],
    ...         "Cl": [33, 52, 70, 118, 166, 215, 340, 480, 640, 860],
    ...     }
    ... )
    >>> rule = wx.FieldEstimator("Cl").fit(survey)
    >>> rule.predictors_, round(rule.skill_, 2)
    (['EC'], 0.99)
    >>> rule.predict({"EC": [1000], "pH": [7.0]}).round(-1).tolist()
    [240.0]
    """

    _kind = "Estimate from field measurements"
    _results = {
        "predictors": "",
        "formula": "",
        "skill": "",
        "p_value": "",
        "error": "",
    }

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "target": [str],
        "predictors": ["array-like", None],
        "scale": [StrOptions(["log", "linear"])],
        "confidence": FRACTION,
        "random_state": ["random_state"],
    }

    def __init__(
        self,
        target: str,
        *,
        predictors: Sequence[str] | None = None,
        scale: str = "log",
        confidence: float = 0.9,
        random_state: int | None = 0,
        verbose: int | bool | None = None,
    ) -> None:
        self.target = target
        self.predictors = predictors
        self.scale = scale
        self.confidence = confidence
        self.random_state = random_state
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self, data: SurveyLike, *, sheet: str | int | None = None
    ) -> FieldEstimator:
        """Learn the relation, and test it on hidden samples.

        Parameters
        ----------
        %(data_survey)s
            One row for each sample, with the target and the field
            measurements. Coordinates are optional.
        %(sheet)s

        Returns
        -------
        FieldEstimator
            The fitted object.
        """
        frame, log = read_table(data, sheet=sheet)
        y, x, apart = self._read(frame, log)
        n = len(y)
        self._choices = [
            c
            for size in (1, 2)
            for c in combinations(range(x.shape[1]), size)
        ]
        random = np.random.default_rng(self.random_state)
        folds = _make_folds(n, apart, random)
        targets = np.column_stack([y, _shuffle(y, x, apart, random)])
        found = self._hide(x, targets, folds)
        usual = _usual(targets, folds)
        skills = 1 - ((targets - found) ** 2).sum(axis=0) / (
            (targets - usual) ** 2
        ).sum(axis=0)
        self.skill_ = float(skills[0])
        self.p_value_ = float(np.mean(skills >= skills[0]))
        useful = self.p_value_ < 0.05 and self.skill_ > 0
        self._set_candidates(x, y)
        designs = [_design(x, c) for c in self._choices]
        best = self._choices[_choose(designs, y[:, None])[0]]
        self._chosen = best if useful else ()
        self.predictors_ = [self._names[c] for c in self._chosen]
        self._weights = _solve(_design(x, self._chosen), y)
        hidden = found[:, 0] if useful else usual[:, 0]
        errors = np.abs(y - hidden)
        self._width = _quantile(errors, self.confidence)
        spread = float(np.sqrt(np.mean((y - hidden) ** 2)))
        self.error_ = (
            float(np.exp(spread)) if self.scale == "log" else spread
        )
        self.formula_ = self._write()
        self.test_ = pd.DataFrame(
            {
                "measured": self._back(y),
                "estimated": self._back(hidden),
                "low": self._back(hidden - self._width),
                "high": self._back(hidden + self._width),
            },
            index=self.data_.index,
        )
        self._explain(log, useful)
        return self._finish(log)

    def predict(
        self, data: Any, *, return_interval: bool = False
    ) -> Any:
        """Estimate the target of new samples.

        Parameters
        ----------
        data : DataFrame, dict or path
            The field measurements, with the same column names.
        return_interval : bool, default=False
            Also return the limits that hold ``confidence`` of the
            new samples.

        Returns
        -------
        ndarray, or three of them
            The estimate, then its low and high limits. NaN if a
            measurement is missing.
        """
        self._check_fitted()
        if isinstance(data, Mapping):
            data = pd.DataFrame(data)
        frame, _ = read_table(data)
        x = np.full((len(frame), len(self._names)), np.nan)
        outside = np.zeros(len(frame), dtype=bool)
        for i in self._chosen:
            name = self._names[i]
            column = find_column(frame, name, "data")
            read = _to_numbers(frame[column])
            if read is None:
                raise SurveyError(f"{name!r} is not all numbers.")
            values = read[0]
            if self._logs[i]:
                values = np.where(values > 0, values, np.nan)
            low, high = self._ranges[i]
            outside |= (values < low) | (values > high)
            x[:, i] = np.log(values) if self._logs[i] else values
        if outside.any():
            warnings.warn(
                f"{int(outside.sum())} sample(s) are outside the "
                "range of the first campaign, where the relation was "
                "not tested.",
                WatexWarning,
                stacklevel=2,
            )
        middle = self._weights[0] + x[
            :, list(self._chosen)
        ] @ np.asarray(self._weights[1:])
        if not return_interval:
            return self._back(middle)
        return (
            self._back(middle),
            self._back(middle - self._width),
            self._back(middle + self._width),
        )

    def to_frame(self) -> pd.DataFrame:
        """Return each sample as it was estimated when hidden."""
        self._check_fitted()
        return self.test_.copy()

    def plot(self, ax: Axes | None = None) -> Axes:
        """Draw the hidden samples, estimated against measured.

        Parameters
        ----------
        ax : matplotlib Axes, optional
            Axes to draw on. New ones are created by default.

        Returns
        -------
        matplotlib Axes
        """
        from ._estimate_plot import plot_test

        self._check_fitted()
        return plot_test(self, ax)

    def _read(
        self, frame: pd.DataFrame, log: list[str]
    ) -> tuple[NDArray, NDArray, NDArray | None]:
        target = find_column(frame, self.target, "target")
        read = _to_numbers(frame[target])
        if read is None:
            raise SurveyError(
                f"{target!r} is not a column of numbers."
            )
        values, limits = read
        names = self._find_predictors(frame, target, log)
        columns = {}
        for name in names:
            numbers = _to_numbers(frame[name])
            if numbers is None:
                raise SurveyError(
                    f"{name!r} is not a column of numbers."
                )
            columns[name] = numbers[0]
        x = np.column_stack(list(columns.values()))
        good = np.isfinite(values) & np.isfinite(x).all(axis=1)
        if not good.all():
            log.append(
                f"{int((~good).sum())} sample(s) with a missing value "
                "were left out."
            )
        if good.sum() < _FEWEST:
            raise SurveyError(
                f"At least {_FEWEST} complete samples are needed, got "
                f"{int(good.sum())}."
            )
        values, limits, x = values[good], limits[good], x[good]
        hidden = np.mean(limits > 0)
        if hidden > _MOST_HIDDEN:
            raise SurveyError(
                f"{hidden:.0%} of the values of {target!r} are under "
                "a detection limit, so there is nothing to learn. A "
                "more sensitive method is needed."
            )
        if hidden:
            log.append(
                f"{int((limits > 0).sum())} value(s) of {target!r} "
                "under a detection limit were taken as half of it."
            )
        if self.scale == "log" and (values <= 0).any():
            raise SurveyError(
                f"{target!r} has values of zero or less, which have "
                "no logarithm. Check them with LabCheck, or use "
                "scale='linear'."
            )
        if np.ptp(values) == 0:
            raise SurveyError(f"{target!r} has only one value.")
        x, names = self._drop_copies(x, names, values, target, log)
        self._names, self._target = names, str(target)
        self._logs = [bool((c > 0).all()) for c in x.T]
        if self.scale == "linear":
            self._logs = [False] * len(names)
        self._ranges = [(c.min(), c.max()) for c in x.T]
        self.data_ = pd.DataFrame(
            np.column_stack([values, x]),
            columns=[self._target, *names],
            index=np.flatnonzero(good),
        )
        x = np.column_stack(
            [
                np.log(c) if log_scale else c
                for c, log_scale in zip(x.T, self._logs, strict=True)
            ]
        )
        y = np.log(values) if self.scale == "log" else values
        return y, x, _read_places(frame[good])

    def _find_predictors(
        self, frame: pd.DataFrame, target: Any, log: list[str]
    ) -> list:
        if self.predictors is not None:
            names = [
                find_column(frame, str(n), "predictors")
                for n in self.predictors
            ]
            if target in names or not names:
                raise SurveyError(
                    "`predictors` needs one column or more, without "
                    "the target."
                )
            return list(dict.fromkeys(names))
        names = [
            c
            for c in frame
            if c != target and normalize_name(c) in _PROBE
        ]
        if not names:
            raise SurveyError(
                "No column of a field probe was found. Columns are: "
                f"{', '.join(map(str, frame.columns))}. Name them "
                "with `predictors`."
            )
        log.append(
            f"Field measurements used: {', '.join(map(str, names))}."
        )
        return names

    def _drop_copies(self, x, names, values, target, log):
        """A column calculated from the target would cheat."""
        keep = []
        for i, name in enumerate(names):
            column = x[:, i]
            if np.ptp(column) == 0:
                log.append(
                    f"{name!r} never changes, and was left out."
                )
                continue
            found = same_ratio(
                column,
                values,
                half_step(column),
                half_step(values),
                0.05,
            )
            if found is not None and found[2] < 0.001:
                log.append(
                    f"{target!r} is {short(found[0])} times {name!r} "
                    f"in {found[1]} samples, so one was probably "
                    f"calculated from the other. {name!r} was left "
                    "out."
                )
                continue
            keep.append(i)
        if not keep:
            raise SurveyError(
                "No predictor is left: they never change, or were "
                "calculated from the target."
            )
        return x[:, keep], [str(names[i]) for i in keep]

    def _hide(
        self, x: NDArray, y: NDArray, folds: list[tuple]
    ) -> NDArray:
        """Estimate each sample with a choice made without it."""
        out = np.empty_like(y)
        for test, train in folds:
            designs = [_design(x[train], c) for c in self._choices]
            inside = y[train]
            best = _choose(designs, inside)
            for k in np.unique(best):
                rows = best == k
                weights = _solve(designs[k], inside[:, rows])
                table = x[np.ix_(test, list(self._choices[k]))]
                out[np.ix_(test, rows)] = (
                    weights[0] + table @ weights[1:]
                )
        return out

    def _set_candidates(self, x: NDArray, y: NDArray) -> None:
        n = len(y)
        total = np.sum(((y - y.mean()) * n / (n - 1)) ** 2)
        rows = [
            {
                "predictors": " + ".join(self._names[i] for i in c),
                "skill": 1
                - float(
                    _hidden_error(_design(x, c), y[:, None])[0] / total
                ),
            }
            for c in self._choices
        ]
        self.candidates_ = (
            pd.DataFrame(rows)
            .sort_values("skill", ascending=False, kind="stable")
            .reset_index(drop=True)
        )

    def _back(self, values: NDArray) -> NDArray:
        return np.exp(values) if self.scale == "log" else values

    def _write(self) -> str:
        first, slopes = self._weights[0], self._weights[1:]
        names = [
            n if n.isidentifier() else f"[{n}]" for n in self._names
        ]
        if self.scale == "linear":
            text = f"{first:.4g}"
            for i, b in zip(self._chosen, slopes, strict=True):
                sign = "-" if b < 0 else "+"
                text += f" {sign} {abs(b):.4g} * {names[i]}"
            return f"{self._target} = {text}"
        text = f"{np.exp(first):.4g}"
        for i, b in zip(self._chosen, slopes, strict=True):
            text += (
                f" * {names[i]}^{b:.3g}"
                if self._logs[i]
                else f" * exp({b:.3g} * {names[i]})"
            )
        return f"{self._target} = {text}"

    def _explain(self, log: list[str], useful: bool) -> None:
        if not useful:
            log.append(
                "The field measurements do not estimate "
                f"{self._target!r} better than chance (p = "
                f"{self.p_value_:.2g}). The estimate is its usual "
                "value for every sample."
            )
        if not np.isfinite(self._width):
            log.append(
                f"{len(self.data_)} samples are too few for an "
                f"interval of {self.confidence:.0%}."
            )
        if len(self.data_) < 30 and useful:
            log.append(
                "This is a first relation from "
                f"{len(self.data_)} samples of one campaign. Check it "
                "on a few new analyses before you rely on it."
            )


# Names that a multi-parameter probe gives, in English and French.
_PROBE = {
    normalize_name(name)
    for known in ("conductivity", "ph", "turbidity")
    for name in (known, *COLUMN_ALIASES.get(known, ()))
} | {
    *("temperature", "temp", "température", "salinity", "salinité"),
    *("salinite", "orp", "redox", "eh", "do", "od", "oxygen"),
    *("dissolvedoxygen", "oxygènedissous", "oxygenedissous"),
}


def _design(x: NDArray, columns: Sequence[int]) -> _Design:
    """Prepare a least-squares fit that serves many targets."""
    part = x[:, list(columns)]
    middle = part.mean(axis=0)
    scale = part.std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    table = np.column_stack([np.ones(len(x)), (part - middle) / scale])
    basis, triangle = np.linalg.qr(table)
    # Two predictors that say the same thing would explode.
    size = np.abs(np.diag(triangle))
    if size.min() < 1e-6 * size.max():
        return _design(x, columns[:-1] if len(columns) > 1 else ())
    return _Design(
        tuple(columns),
        middle,
        scale,
        basis,
        (basis**2).sum(axis=1),
        triangle,
    )


def _hidden_error(design: _Design, y: NDArray) -> NDArray:
    """Return the squared error with each sample hidden in turn."""
    left = y - design.basis @ (design.basis.T @ y)
    hold = np.maximum(1 - design.leverage, 1e-9)
    return ((left / hold[:, None]) ** 2).sum(axis=0)


def _choose(designs: list[_Design], y: NDArray) -> NDArray:
    """Return the best design for each target."""
    scores = [
        _hidden_error(d, y)
        * (1 if len(d.columns) > 1 else 1 - _SECOND)
        for d in designs
    ]
    return np.array(scores).argmin(axis=0)


def _solve(design: _Design, y: NDArray) -> NDArray:
    """Return the constant, then the weight of each predictor."""
    found = np.linalg.solve(design.triangle, design.basis.T @ y)
    slopes = found[1:].T / design.scale
    first = found[0] - slopes @ design.middle
    return (
        np.vstack([first, slopes.T])
        if y.ndim > 1
        else np.r_[first, slopes]
    )


def _shuffle(
    y: NDArray, x: NDArray, apart: NDArray | None, random: Any
) -> NDArray:
    """Mix the target, but keep close stations alike."""
    n = len(y)
    likeness = usual = float("nan")
    if apart is not None:
        likeness, usual = find_likeness(
            [y, *x.T], np.zeros(n, dtype=int), apart
        )
    draws = random.normal(size=(n, _MIXED))
    if likeness > 0:
        alike = likeness ** (apart / usual)
        # A small part keeps two stations at one place possible.
        root = np.linalg.cholesky(alike + 1e-6 * np.eye(n))
        draws = root @ draws
    ranks = draws.argsort(axis=0).argsort(axis=0)
    return np.sort(y)[ranks]


def _make_folds(n, apart, random) -> list[tuple]:
    everyone = np.arange(n)
    if n > _ALONE:
        if apart is None:
            order = random.permutation(n)
        else:
            # Stations that follow each other are hidden together.
            order = np.argsort(apart[apart.sum(axis=1).argmax()])
        parts = np.array_split(order, _PARTS)
        return [(p, np.setdiff1d(everyone, p)) for p in parts]
    folds = []
    for i in range(n):
        lost = [i]
        if apart is not None:
            order = np.argsort(apart[i], kind="stable")
            lost += [j for j in order if j != i][:_CLOSE]
        folds.append((np.array([i]), np.setdiff1d(everyone, lost)))
    return folds


def _usual(y: NDArray, folds: list[tuple]) -> NDArray:
    out = np.empty_like(y)
    for test, train in folds:
        out[test] = y[train].mean(axis=0)
    return out


def _quantile(errors: NDArray, confidence: float) -> float:
    """Return the width that holds a new sample."""
    rank = int(np.ceil((len(errors) + 1) * confidence - 1e-9))
    if rank > len(errors):
        return float("inf")
    return float(np.sort(errors)[rank - 1])


def _read_places(frame: pd.DataFrame) -> NDArray | None:
    found, _ = find_columns(frame, [], _PLACES)
    for pair in (("easting", "northing"), ("longitude", "latitude")):
        if set(pair) <= set(found):
            read = [_to_numbers(frame[found[n]]) for n in pair]
            if any(r is None for r in read):
                continue
            places = np.column_stack([r[0] for r in read])
            if np.isfinite(places).all():
                return distances(
                    places, degrees=pair[0] == "longitude"
                )
    return None
