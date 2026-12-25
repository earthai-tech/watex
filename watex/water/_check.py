from __future__ import annotations

import re
from collections.abc import Mapping
from itertools import combinations
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.registry import register
from ..api.typing import NDArray, SurveyLike
from ..base import BaseSurveyModel
from ..compat.sklearn import FRACTION
from ..decorators import with_docs
from ..exceptions import SurveyError, ValidationError
from ..io._table import read_table
from ..io._water import _ABSENT, _BRACKETS, _LESS, TRACES
from ..utils.chemistry import EQUIVALENT
from ..utils.ranks import compare_ranks, correct
from ..utils.ratios import FEWEST, half_step, same_ratio
from ..utils.validation import (
    COLUMN_ALIASES,
    find_column,
    known_name,
    short,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes

NEGATIVE = "negative values"
BELOW = "negative beyond the limit"
ZERO = "zeros in place of small values"
UNDER = "under the limit of the method"
COPIED = "constant ratio"
DISAGREE = "two measurements disagree"
BATCH = "laboratory batches differ"
# What can be read, or not, as a content of the water.
_CONTENTS = {
    *EQUIVALENT,
    *TRACES,
    *("alkalinity", "tds", "conductivity", "turbidity"),
    *("phosphate", "phosphates", "cod", "dco", "bod", "bod5", "dbo5"),
}
_PLACES = {
    *("longitude", "latitude", "easting", "northing", "distance"),
    *("elevation", "depth", "x", "y", "z", "id", "no", "sample"),
}
# These go below zero in nature.
_SIGNED = {
    *("orp", "eh", "redox", "potentialredox", "potentielredox"),
    *("temperature", "temp", "airtemperature"),
}
# Often measured in the field, and again in the laboratory.
_PROBED = {"conductivity", "ph", "tds", "turbidity"}
# A probe calculates one from the other, so their product is steady.
_STEADY = 1.05
# Two columns of one quantity should be closer than this ratio.
_FAR = 1.2
# Above this part of the samples, nearly all of them are copied.
_MOST = 0.8
# Risk of a false alarm, for each kind of search in the table.
_RISK = 0.01


@register(
    "water.lab_check",
    summary="First check of a laboratory table",
    status="experimental",
    assumptions=(
        "Two analyses of one sample are independent, each with the "
        "error given."
    ),
)
@with_docs(SHARED_DOCS)
class LabCheck(BaseSurveyModel):
    """Check a laboratory table before any calculation.

    It finds what a statistic cannot forgive: negative contents,
    values that the method cannot see, columns that were calculated
    from another one, two measurements of the same thing that
    disagree, zeros written for small values, and two batches of the
    laboratory that differ. The clean table is ready for the other
    methods of WATex.

    Parameters
    ----------
    limits : dict, optional
        Lowest content that each method of the laboratory can
        measure, in the unit of your column: ``{"Cd": 0.02}``. It is
        the start of the range in the notice of the method. The lower
        values become ``"<0.02"``.
    batch : str, optional
        Column that names the batch, the day or the sheet of the
        laboratory. WATex then compares the batches, and looks for
        calculated columns in each one.
    error : float, default=0.05
        Usual error of one analysis: 0.05 is 5 percent. Two columns
        whose ratio is much steadier than this were not both
        measured.
    %(verbose)s

    Attributes
    ----------
    quantity_ : ndarray of str
        The columns of numbers that were checked.
    problems_ : DataFrame
        One row for each problem: ``problem``, ``quantity``,
        ``other``, the second column if there is one, ``samples``,
        the number of samples concerned, ``batch``, if it is only in
        one, and ``detail``.
    summary_ : DataFrame
        For each quantity, the number of samples ``measured``,
        ``under_limit`` (or written as zero), ``negative`` and
        ``missing``, and ``doubtful``: True if its ratio to another
        column is constant.
    table_ : DataFrame
        Your table, with the values under a limit written such as
        ``"<0.02"``. A negative content without a known limit is
        left empty.
    fit_log_ : list of str
        What WATex decided, and what to check.

    Notes
    -----
    Every analysis has an error, so the ratio of two measured columns
    changes from sample to sample, even when they come from the same
    salt. WATex counts the samples that share one ratio within the
    rounding of the numbers, and compares it with what ``error``
    allows. It cannot say which of the two columns was measured. A
    probe also calculates some of its values, such as the dissolved
    solids: this is normal, but they are not a second proof.

    Two batches can also differ because their samples come from
    different places. Look at the map before you blame the
    laboratory.

    Examples
    --------
    >>> import pandas as pd
    >>> import watex as wx
    >>> lab = pd.DataFrame(
    ...     {
    ...         "site": ["R1", "R2", "R3", "R4", "R5", "R6", "R7"],
    ...         "Cl": [40, 70, 110, 190, 320, 500, 900],
    ...         "Na": [20, 35, 55, 95, 160, 250, 450],
    ...         "Cd": [0.05, -0.01, 0.01, -0.02, 0, 0.04, 0.01],
    ...     }
    ... )
    >>> check = wx.LabCheck(limits={"Cd": 0.02}).fit(lab)
    >>> check.problems_[["problem", "quantity", "other", "samples"]]
                             problem quantity other  samples
    0                negative values       Cd              2
    1  under the limit of the method       Cd              3
    2                 constant ratio       Na    Cl        7
    >>> check.table_["Cd"].tolist()
    [0.05, '<0.02', '<0.02', '<0.02', '<0.02', 0.04, '<0.02']
    """

    _kind = "Check of a laboratory table"
    _results = {"quantity": ""}

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "limits": [Mapping, None],
        "batch": [str, None],
        "error": FRACTION,
    }

    def __init__(
        self,
        *,
        limits: Mapping[str, float] | None = None,
        batch: str | None = None,
        error: float = 0.05,
        verbose: int | bool | None = None,
    ) -> None:
        self.limits = limits
        self.batch = batch
        self.error = error
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self, data: SurveyLike, *, sheet: str | int | None = None
    ) -> LabCheck:
        """Check the table.

        Parameters
        ----------
        %(data_survey)s
            One row for each sample.
        %(sheet)s

        Returns
        -------
        LabCheck
            The fitted object.
        """
        frame, log = read_table(data, sheet=sheet)
        batches = None
        skipped = []
        if self.batch is not None:
            column = find_column(frame, self.batch, "batch")
            if frame[column].isna().any():
                raise SurveyError(
                    f"Column {column!r} has an empty cell. Name the "
                    "batch of each sample."
                )
            batches = frame[column].astype(str).str.strip().to_numpy()
            skipped.append(column)
        numbers = self._read(frame, skipped, log)
        limits = self._method_limits(frame, numbers)
        self._problems: list[dict] = []
        self.table_ = frame.copy()
        rows = []
        for name in list(numbers):
            rows.append(
                self._clean(name, *numbers[name], limits.get(name))
            )
        self._numbers = {n: v for n, (v, _) in numbers.items()}
        self._hidden = {n: h for n, (_, h) in numbers.items()}
        doubtful = self._find_copies(batches)
        self._compare_twins()
        if batches is not None:
            self._compare_batches(batches)
        self.quantity_ = np.array(list(numbers), dtype=object)
        self.summary_ = pd.DataFrame(rows)
        self.summary_["doubtful"] = [
            n in doubtful for n in self.summary_["quantity"]
        ]
        self.problems_ = pd.DataFrame(
            self._problems,
            columns=[
                *("problem", "quantity", "other", "samples"),
                *("batch", "detail"),
            ],
        )
        log += [f"{p['detail']}" for p in self._problems]
        if not self._problems:
            log.append(
                "No problem was found. This does not show that the "
                "analyses are right: check the ionic balance with "
                "WaterQuality."
            )
        return self._finish(log)

    def to_frame(self) -> pd.DataFrame:
        """Return the problems, one in each row."""
        self._check_fitted()
        return self.problems_.copy()

    def plot(self, ax: Axes | None = None) -> Axes:
        """Draw what each column is worth.

        Parameters
        ----------
        ax : matplotlib Axes, optional
            Axes to draw on. New ones are created by default.

        Returns
        -------
        matplotlib Axes
        """
        from ._check_plot import plot_check

        self._check_fitted()
        return plot_check(self, ax)

    def _read(
        self, frame: pd.DataFrame, skipped: list, log: list[str]
    ) -> dict[str, tuple[NDArray, NDArray]]:
        out, texts = {}, []
        for column in frame:
            known = known_name(column)
            if column in skipped or known in {"site", *_PLACES}:
                continue
            read = _to_numbers(frame[column])
            if read is None:
                texts.append(str(column))
            elif np.isfinite(read[0]).any() or read[1].any():
                out[column] = read
        if not out:
            raise SurveyError("No column of numbers was found.")
        if texts:
            log.append(
                "Columns that are not numbers were not checked: "
                f"{', '.join(texts)}."
            )
        return out

    def _method_limits(
        self, frame: pd.DataFrame, numbers: Mapping[str, Any]
    ) -> dict[Any, float]:
        out = {}
        for name, value in (self.limits or {}).items():
            matches = [
                c
                for c in numbers
                if c == name or known_name(c) == known_name(name)
            ]
            if name in matches:
                matches = [name]
            if not matches:
                raise SurveyError(
                    f"`limits` names {name!r}, which is not a column "
                    f"of numbers. They are: "
                    f"{', '.join(map(str, numbers))}."
                )
            if not isinstance(value, (int, float)) or not value > 0:
                raise ValidationError(
                    f"The limit of {name!r} must be a number above "
                    f"zero, got {value!r}."
                )
            out.update(dict.fromkeys(matches, float(value)))
        return out

    def _add(self, problem, quantity, samples, detail, **more) -> None:
        self._problems.append(
            {
                "problem": problem,
                "quantity": str(quantity),
                "other": more.get("other", ""),
                "samples": int(samples),
                "batch": more.get("batch", ""),
                "detail": detail,
            }
        )

    def _clean(
        self,
        name: Any,
        values: NDArray,
        hidden: NDArray,
        limit: float | None,
    ) -> dict:
        """Hide what the method cannot see, and count it."""
        negative = values < 0
        content = limit is not None or known_name(name) in _CONTENTS
        if known_name(name) in _SIGNED:
            negative[:] = False
        if negative.any():
            action = (
                f"They are now '<{limit:g}'."
                if limit is not None
                else "They were left empty. Give the limit of the "
                "method with `limits`."
                if content
                else "Is this possible for this quantity?"
            )
            self._add(
                NEGATIVE,
                name,
                negative.sum(),
                f"{name}: {_samples(negative.sum())} below zero. "
                "The instrument saw less than in its blank, or a "
                f"'<' became a '-'. {action}",
            )
            if limit is not None and values[negative].min() < -limit:
                deep = int((values < -limit).sum())
                worst = -values[negative].min()
                self._add(
                    BELOW,
                    name,
                    deep,
                    f"{name}: {_samples(deep)} below -{limit:g}, down "
                    f"to -{worst:g}. The errors are larger than the "
                    f"limit {limit:g}, so '<{limit:g}' says too much. "
                    "Ask for the blanks of the laboratory. Until "
                    f"then, a limit of {worst:g} is safer.",
                )
        zero = (values == 0) & ~hidden & content
        if limit is None and zero.any():
            self._add(
                ZERO,
                name,
                zero.sum(),
                f"{name}: {_samples(zero.sum())} at zero. A "
                "laboratory cannot measure zero, only less than its "
                "limit. Give the limit of the method with `limits`.",
            )
        else:
            zero[:] = False
        under = np.zeros(len(values), dtype=bool)
        if limit is not None:
            under = (values < limit) & ~hidden
            seen = under & ~negative
            if seen.any():
                self._add(
                    UNDER,
                    name,
                    seen.sum(),
                    f"{name}: {_samples(seen.sum())} from 0 to "
                    f"{limit:g}, too low for the method. They are "
                    f"now '<{limit:g}'.",
                )
        lost = negative & content & ~under
        if under.any() or lost.any():
            cells = self.table_[name].astype(object)
            cells[under] = f"<{limit:g}" if limit is not None else None
            cells[lost] = np.nan
            self.table_[name] = cells
        count = {
            "quantity": str(name),
            "measured": int((np.isfinite(values) & ~hidden).sum()),
            "under_limit": int(
                (hidden | zero | (under & ~negative)).sum()
            ),
            "negative": int(negative.sum()),
            "missing": int((~np.isfinite(values) & ~hidden).sum()),
        }
        count["measured"] -= int((under | negative | zero).sum())
        hidden |= under | lost
        return count

    def _find_copies(self, batches: NDArray | None) -> set[str]:
        """Find the columns that keep one ratio."""
        useful = {
            n: np.where(self._hidden[n], np.nan, v)
            for n, v in self._numbers.items()
        }
        steps = {n: half_step(v) for n, v in useful.items()}
        parts = [("", slice(None))]
        if batches is not None:
            parts += [(b, batches == b) for b in pd.unique(batches)]
        pairs = list(combinations(useful, 2))
        risk = _RISK / max(len(pairs) * len(parts), 1)
        links = []
        for x, y in pairs:
            both = np.isfinite(useful[x] + useful[y])
            seen = []
            for batch, rows in parts:
                found = same_ratio(
                    useful[x][rows],
                    useful[y][rows],
                    steps[x],
                    steps[y],
                    self.error,
                )
                if found is None or found[2] >= risk:
                    continue
                most = found[1] > _MOST * both[rows].sum()
                seen.append((most, (x, y, batch, *found[:2])))
                if most and not batch:
                    # The batches would only repeat it.
                    break
            # A batch that is nearly all copied explains more than a
            # part of the table.
            links += [s for most, s in seen if most] or [
                s for _, s in seen
            ]
        doubtful = set()
        order = {n: i for i, n in enumerate(useful)}
        for x, y, batch, ratio, count in _shortest(links, order):
            total = np.isfinite(useful[x] + useful[y])
            if batch:
                total = total & (batches == batch)
            where = f" of batch {batch!r}" if batch else ""
            text = (
                f"{y} is {short(ratio)} times {x} in {count} of "
                f"{total.sum()} samples{where}, closer than two "
                "analyses can be. One was probably calculated from "
                "the other: ask the laboratory."
            )
            if {known_name(x), known_name(y)} == {
                "tds",
                "conductivity",
            }:
                text = (
                    f"{y} is {short(ratio)} times {x} in {count} of "
                    f"{total.sum()} samples{where}, so it was "
                    "calculated. In mg/L and µS/cm, the dissolved "
                    "solids are usually 0.5 to 0.8 times the "
                    "conductivity."
                )
            self._add(
                COPIED, y, count, text, other=str(x), batch=batch
            )
            doubtful |= {str(x), str(y)}
        return doubtful

    def _compare_twins(self) -> None:
        """Compare two columns of the same quantity."""
        twins: dict[str, list] = {}
        for name in self._numbers:
            known = _twin_name(name)
            if known in COLUMN_ALIASES:
                twins.setdefault(known, []).append(name)
        for x in twins.get("conductivity", []):
            for y in twins.get("resistivity", []):
                self._compare_inverse(x, y)
        for known, names in twins.items():
            for x, y in combinations(names, 2):
                a, b = self._numbers[x], self._numbers[y]
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratio = np.maximum(a / b, b / a)
                far = np.flatnonzero(ratio > _FAR)
                if len(far):
                    self._add(
                        DISAGREE,
                        y,
                        len(far),
                        f"{x} and {y} are both the {known}, and "
                        f"differ by more than {_FAR - 1:.0%} in "
                        f"{_samples(len(far))}: "
                        f"{self._sites(far)}.",
                        other=str(x),
                    )

    def _compare_inverse(self, x: Any, y: Any) -> None:
        """Find a typing error between conductivity and resistivity."""
        a, b = self._numbers[x], self._numbers[y]
        product = np.where((a > 0) & (b > 0), a * b, np.nan)
        known = np.isfinite(product)
        if known.sum() < FEWEST:
            return
        usual = np.nanmedian(product)
        with np.errstate(invalid="ignore"):
            far = np.maximum(product / usual, usual / product)
            wrong = np.flatnonzero(far > _STEADY)
        # If most of them agree, the others are errors.
        if len(wrong) and len(wrong) < (1 - _MOST) * known.sum():
            said = ", ".join(
                f"{self._sites([i])} ({x} {short(a[i])}, but "
                f"{short(usual / b[i])} from {y})"
                for i in wrong
            )
            self._add(
                DISAGREE,
                x,
                len(wrong),
                f"{x} and {y} are the inverse of each other, except "
                f"in {_samples(len(wrong))}: {said}. This is "
                "probably a typing error.",
                other=str(y),
            )

    def _sites(self, rows: NDArray) -> str:
        column = next(
            (c for c in self.table_ if known_name(c) == "site"), None
        )
        names = [
            f"row {i + 1}"
            if column is None
            else str(self.table_[column].iloc[i])
            for i in rows
        ]
        more = f" and {len(names) - 8} others"
        return ", ".join(names[:8]) + (more if len(names) > 8 else "")

    def _compare_batches(self, batches: NDArray) -> None:
        """Test if a batch is above the others for a quantity."""
        rows = []
        for name, values in self._numbers.items():
            hidden = self._hidden[name]
            known = np.isfinite(values) | hidden
            seen = np.where(hidden, 0.0, np.abs(values))
            if known_name(name) in _SIGNED or not hidden.any():
                seen = values
            else:
                # All the hidden values are equal.
                top = np.nanmax(self._limit_of(name))
                seen = np.where(seen < top, 0.0, seen)
            for a, b in combinations(pd.unique(batches), 2):
                one = seen[known & (batches == a)]
                two = seen[known & (batches == b)]
                if min(len(one), len(two)) < 3:
                    continue
                if np.ptp(np.r_[one, two]) == 0:
                    continue
                rows.append((name, a, b, one, two))
        tests = correct(
            np.array([compare_ranks(r[3], r[4]) for r in rows]), "holm"
        )
        for (name, a, b, one, two), p in zip(rows, tests, strict=True):
            if p < 0.05:
                self._add(
                    BATCH,
                    name,
                    len(one) + len(two),
                    f"{name}: the median is {short(np.median(one))} "
                    f"in batch {a!r} and {short(np.median(two))} in "
                    f"batch {b!r}, which is hardly chance "
                    f"(p = {p:.2g}). The place of the samples or the "
                    "laboratory can explain it.",
                    batch=f"{a}, {b}",
                )

    def _limit_of(self, name: Any) -> NDArray:
        """Return the detection limits written in the clean table."""
        out = [0.0]
        for cell in self.table_[name]:
            less = isinstance(cell, str) and _LESS.fullmatch(cell)
            if less:
                out.append(float(less[1].replace(",", ".")))
        return np.array(out)


def _twin_name(column: Any) -> str:
    """Also understand a name with a place, such as "EC probe"."""
    known = known_name(column)
    if known in COLUMN_ALIASES:
        return known
    for word in re.split(r"[\s_.\-]+", _BRACKETS.sub("", str(column))):
        if known_name(word) in _PROBED:
            return known_name(word)
    return known


def _to_numbers(column: pd.Series) -> tuple[NDArray, NDArray] | None:
    """Return the values, and those written under a limit."""
    values = np.full(len(column), np.nan)
    hidden = np.zeros(len(column), dtype=bool)
    for i, cell in enumerate(column):
        if cell is None or cell is pd.NA:
            continue
        if isinstance(cell, (bool, np.bool_)):
            return None
        if isinstance(cell, str):
            if _LESS.fullmatch(cell):
                hidden[i] = True
                continue
            if cell.strip().lower() in {"", "nan", *_ABSENT}:
                continue
            cell = cell.strip().replace(",", ".")
        try:
            values[i] = float(cell)
        except (TypeError, ValueError):
            return None
    values[np.isinf(values)] = np.nan
    return values, hidden


def _shortest(links: list[tuple], order: Mapping[Any, int]) -> list:
    """Keep one link for each column that repeats another one."""
    groups: dict[Any, Any] = {}

    def root(key: tuple) -> tuple:
        while groups.get(key, key) != key:
            key = groups[key]
        return key

    kept = []
    for link in sorted(
        links, key=lambda k: (-k[4], order[k[0]], order[k[1]])
    ):
        x, y, batch = link[:3]
        first, second = root((batch, x)), root((batch, y))
        whole = root(("", x)) == root(("", y))
        if first == second or (batch and whole):
            continue
        groups[second] = first
        kept.append(link)
    return kept


def _samples(count: int) -> str:
    return f"{count} sample" + ("s" if count > 1 else "")
