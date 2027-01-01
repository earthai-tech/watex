from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd
from scipy.stats import beta

from ..api.docs import SHARED_DOCS
from ..api.registry import register
from ..api.typing import SurveyLike
from ..base import BaseSurveyModel
from ..compat.sklearn import FRACTION, SHARE
from ..decorators import with_docs
from ..exceptions import ValidationError
from ..io import read_water
from ..water._limits import HEALTH, PH_RANGE

if TYPE_CHECKING:
    from matplotlib.axes import Axes

#: What must be known for each batch, by default.
_NEEDED = ("e_coli", "turbidity", "ph", "chlorine")
# Lowest and highest value of a batch that can leave.
_RANGES = {
    "turbidity": (0.0, 1.0),
    "ph": PH_RANGE,
    "chlorine": (0.2, 5.0),
}


@register(
    "treatment.batch_release",
    summary="Release, hold or reject each batch of treated water",
    status="stable",
    assumptions=(
        "The sample represents its batch, and the batch waits for "
        "the results before it leaves."
    ),
)
@with_docs(SHARED_DOCS)
class BatchRelease(BaseSurveyModel):
    """Say which batches of treated water can leave the plant.

    The rule is safe: a batch leaves only if every needed value is
    known and inside its range. A missing value, or one too close to
    its limit, holds the batch.

    Parameters
    ----------
    needed : sequence of str, optional
        What must be measured in each batch. By default, the germs,
        the turbidity, the pH and the free chlorine. Add the
        substances of your raw water: ``["e_coli", "turbidity", "ph",
        "chlorine", "arsenic"]``.
    ranges : dict, optional
        Highest value, or lowest and highest, of a substance:
        ``{"arsenic": 0.01, "chlorine": (0.3, 2)}``. They replace
        those of WATex.
    margin : float, default=0.8
        Part of a limit above which the batch is held, until a second
        analysis confirms it. With 1.0, only the limit counts.
    confidence : float, default=0.95
        Chance that the real part of bad batches is under ``worst_``.
    %(verbose)s

    Attributes
    ----------
    table_ : DataFrame
        One row for each batch: ``decision``, which is ``"release"``,
        ``"hold"`` or ``"reject"``, and the ``reason``.
    released_, held_, rejected_ : int
        Number of batches.
    in_a_row_ : int
        Batches released in a row, until the last one.
    worst_ : float
        Largest part of batches to reject that these results still
        allow. Held batches are not counted.
    data_ : DataFrame
        The analyses, as WATex read them.

    Notes
    -----
    The ranges for turbidity (1 NTU at most) and free chlorine (0.2 to
    5 mg/L) are usual for a disinfected water. The substances follow
    the health limits of :class:`~watex.WaterQuality`. Your authority
    may ask for others.

    With no bad batch in ``n``, the part of bad batches can still be
    ``1 - (1 - confidence) ** (1 / n)``: 3.3 percent after 90 days.

    Examples
    --------
    >>> import watex as wx
    >>> mine = wx.simulate_mine_water()
    >>> gate = wx.BatchRelease(
    ...     ["e_coli", "turbidity", "ph", "chlorine", "arsenic"]
    ... )
    >>> gate = gate.fit(mine.batches)
    >>> gate.released_, gate.held_, gate.rejected_
    (351, 8, 6)
    """

    _kind = "Release of batches"
    _reader = staticmethod(read_water)
    _results = {
        "released": "",
        "held": "",
        "rejected": "",
        "in_a_row": "",
        "worst": "",
    }
    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "needed": ["array-like", None],
        "ranges": [Mapping, None],
        "margin": SHARE,
        "confidence": FRACTION,
    }

    def __init__(
        self,
        needed: Sequence[str] | None = None,
        *,
        ranges: Mapping[str, Any] | None = None,
        margin: float = 0.8,
        confidence: float = 0.95,
        verbose: int | bool | None = None,
    ) -> None:
        self.needed = needed
        self.ranges = ranges
        self.margin = margin
        self.confidence = confidence
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        data: SurveyLike,
        *,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> BatchRelease:
        """Decide for each batch.

        Parameters
        ----------
        %(data_survey)s
            One row for each batch, in the order of time.
        %(columns)s
        %(sheet)s

        Returns
        -------
        BatchRelease
            The fitted object.
        """
        frame = read_water(data, columns=columns, sheet=sheet)
        log = list(frame.attrs["log"])
        ranges = self._read_ranges()
        needed = list(_NEEDED if self.needed is None else self.needed)
        if not needed:
            raise ValidationError(
                "`needed` is empty. Name what must be measured."
            )
        without = [n for n in needed if n not in ranges]
        if without:
            raise ValidationError(
                f"No limit is known for {', '.join(without)}. Give "
                "it with `ranges`."
            )
        absent = [n for n in needed if n not in frame]
        if absent:
            log.append(
                f"Your file has no {', '.join(absent)}, so no batch "
                "can be released."
            )
        rows = [
            self._decide(frame, i, needed, ranges)
            for i in range(len(frame))
        ]
        table = pd.DataFrame(rows, columns=["decision", "reason"])
        table.insert(0, "batch", frame["site"].to_numpy())
        self.data_, self.table_ = frame, table
        decision = table["decision"]
        self.released_ = int((decision == "release").sum())
        self.held_ = int((decision == "hold").sum())
        self.rejected_ = int((decision == "reject").sum())
        stops = np.flatnonzero(decision != "release")
        last = stops[-1] + 1 if len(stops) else 0
        self.in_a_row_ = int(len(table) - last)
        good, bad = self.released_, self.rejected_
        self.worst_ = (
            float(beta.ppf(self.confidence, bad + 1, good))
            if good
            else 1.0
        )
        return self._finish(log)

    def to_frame(self) -> pd.DataFrame:
        """Return a copy of ``table_``.

        Returns
        -------
        DataFrame
            One row for each batch.
        """
        self._check_fitted()
        return self.table_.copy()

    @with_docs(SHARED_DOCS)
    def plot(self, *, ax: Axes | None = None) -> Axes:
        """Draw what stopped the batches, in their order.

        Parameters
        ----------
        %(ax)s

        Returns
        -------
        matplotlib Axes
        """
        from ._plot_reuse import plot_release

        self._check_fitted()
        return plot_release(self, ax)

    def _read_ranges(self) -> dict[str, tuple[float, float]]:
        ranges = {n: (0.0, v) for n, v in HEALTH.items()}
        ranges |= {"e_coli": (0.0, 0.0), **_RANGES}
        for name, given in (self.ranges or {}).items():
            ends = np.atleast_1d(np.asarray(given, dtype=float))
            if len(ends) == 1:
                ends = np.array([0.0, ends[0]])
            if len(ends) != 2 or not 0 <= ends[0] < ends[1]:
                raise ValidationError(
                    f"The range of {name!r} is its highest value, or "
                    f"(lowest, highest). Got {given!r}."
                )
            ranges[name] = (float(ends[0]), float(ends[1]))
        return ranges

    def _decide(
        self,
        frame: pd.DataFrame,
        row: int,
        needed: list[str],
        ranges: Mapping[str, tuple[float, float]],
    ) -> tuple[str, str]:
        """Return the decision for a batch, and why."""
        below = frame.attrs["below"]
        bad, wait = [], []
        for name in dict.fromkeys([*needed, *frame]):
            if name not in ranges:
                continue
            low, high = ranges[name]
            value = frame[name].iloc[row] if name in frame else np.nan
            least = below.get(name, {}).get(row)
            if least is not None:
                # "<1" germ means none, "<0.02" arsenic says nothing.
                clear = 1.0 if name == "e_coli" else high
                value = low if least <= clear and not low else np.nan
            if np.isnan(value):
                if name in needed:
                    wait.append(f"no {name}")
            elif not low <= value <= high:
                bad.append(f"{name} {value:g}")
            elif (
                name not in ("ph", "chlorine", "e_coli")
                and value > self.margin * high
            ):
                wait.append(f"{name} {value:g} is close to its limit")
        if bad:
            return "reject", ", ".join(bad)
        if wait:
            return "hold", ", ".join(wait)
        return "release", ""
