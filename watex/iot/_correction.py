from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.registry import Reference, register
from ..api.typing import NDArray, SurveyLike
from ..base import BaseSurveyModel
from ..compat.sklearn import YES_NO
from ..decorators import with_docs
from ..exceptions import SurveyError
from ..io import read_station
from ..io._river import to_dates
from ..io._station import one_site
from ..io._table import read_table
from ..utils.validation import short

if TYPE_CHECKING:
    from matplotlib.axes import Axes

RATINGS = ("excellent", "good", "fair", "poor")
#: After the last visit, nobody knows yet.
OPEN, REMOVED = "open", "removed"


class Rule(NamedTuple):
    """What the USGS accepts for a probe."""

    #: The error is a part of the value, and not a difference.
    relative: bool
    #: Highest error of excellent, good and fair records.
    steps: tuple[float, float, float]
    #: Above, the record is not used at all.
    most: float
    #: Smallest error that matters, in the unit of the probe.
    least: float = 0.0


#: Wagner et al. 2000, tables 7 to 9. Parts, not percents.
RULES = {
    "temperature": Rule(False, (0.2, 0.5, 0.8), 2.0),
    "ph": Rule(False, (0.2, 0.5, 0.8), 2.0),
    "dissolved_oxygen": Rule(False, (0.3, 0.5, 0.8), 2.0),
    "conductivity": Rule(True, (0.03, 0.10, 0.15), 0.30, 5.0),
    "turbidity": Rule(True, (0.05, 0.10, 0.15), 0.30, 2.0),
}
_NUMBERS = (
    "before",
    "after",
    "field_before",
    "field_after",
    "standard",
    "reading",
)
_ERRORS = [
    "date",
    "quantity",
    "fouling",
    "drift",
    "total",
    "rating",
    "corrected",
]


@register(
    "iot.probe_correction",
    summary="Values of dirty or drifting probes, corrected by visits",
    status="experimental",
    assumptions=(
        "Between two visits, the dirt and the drift grow at a "
        "constant rate, from zero after the first one."
    ),
    reference=Reference(
        authors=(
            "Wagner, Richard J.",
            "Boulger, Robert W.",
            "Oblinger, Carolyn J.",
            "Smith, Brett A.",
        ),
        year=2006,
        title=(
            "Guidelines and Standard Procedures for Continuous "
            "Water-Quality Monitors: Station Operation, Record "
            "Computation, and Data Reporting"
        ),
        journal="U.S. Geological Survey Techniques and Methods",
        volume="1-D3",
        pages="",
        doi="10.3133/tm1D3",
    ),
)
@with_docs(SHARED_DOCS)
class ProbeCorrection(BaseSurveyModel):
    """Correct a probe that got dirty or lost its calibration.

    At each visit, you read the probe before and after you clean it,
    then in a standard solution. The first difference is the dirt, the
    second one is the drift. WATex spreads them back until the visit
    before, and rates the record.

    Parameters
    ----------
    always : bool, default=False
        Correct small errors too. By default, an error that the USGS
        accepts is left: a correction would only add noise.
    %(verbose)s

    Attributes
    ----------
    corrected_ : DataFrame
        The records after the correction. Values with an error too
        large to correct are missing.
    errors_ : DataFrame
        One row for each probe and visit: ``fouling``, ``drift`` and
        ``total``, what must be added to the probe at that date, as a
        part of its value, or in its unit for the pH, the temperature
        and the oxygen. Then the ``rating``, and if it was
        ``corrected``.
    ratings_ : DataFrame
        For each probe, percent of its values that are
        ``"excellent"``, ``"good"``, ``"fair"``, ``"poor"``,
        ``"removed"``, or still ``"open"`` after the last visit.
    grades_ : DataFrame
        The same words, for each date.
    visits_ : int
        Number of visits.
    adjusted_, removed_ : int
        Number of values that changed, and that were removed.
    data_ : DataFrame
        The records, as WATex read them.

    See Also
    --------
    watex.SensorCheck : Find the broken values first.

    Notes
    -----
    With ``before`` and ``after`` the readings around the cleaning,
    ``standard`` the true value of the solution and ``reading`` what
    the clean probe shows in it, the correction at the visit is::

        fouling = (after - before) / before
        drift = (standard - reading) / reading

    For the pH, the temperature and the oxygen, nothing is divided.
    When the river changes during the cleaning, write what another
    probe shows at both moments in ``field_before`` and
    ``field_after``: this change is taken out of the fouling.

    The rating follows the sum of both, without their signs. Opposite
    errors can cancel each other, but the record is not better.

    Examples
    --------
    >>> import watex as wx
    >>> station = wx.simulate_station(90)
    >>> probe = wx.ProbeCorrection()
    >>> probe = probe.fit(station.records, station.visits)
    >>> probe.visits_
    6
    """

    _kind = "Correction of the probes"
    _reader = staticmethod(read_station)
    _results = {"visits": "", "adjusted": "", "removed": ""}
    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "always": YES_NO
    }

    def __init__(
        self,
        *,
        always: bool = False,
        verbose: int | bool | None = None,
    ) -> None:
        self.always = always
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        data: SurveyLike,
        visits: SurveyLike,
        *,
        site: str | None = None,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> ProbeCorrection:
        """Correct the records with the notes of the visits.

        Parameters
        ----------
        %(data_survey)s
            The records of a station, as for ``read_station``.
        visits : path or DataFrame
            One row for each visit and probe, with ``date``,
            ``quantity`` such as ``"turbidity"``, and ``before`` and
            ``after``, or ``standard`` and ``reading``, or all four.
            Several solutions take several rows.
        site : str, optional
            The station, if the records have several.
        %(columns)s
        %(sheet)s

        Returns
        -------
        ProbeCorrection
            The fitted object.
        """
        frame = read_station(
            data, site=site, columns=columns, sheet=sheet
        )
        one_site(frame)
        log = list(frame.attrs["log"])
        notes = _read_visits(visits, site, log)
        known = [q for q in notes["quantity"].unique() if q in frame]
        for name in notes["quantity"].unique():
            if name not in RULES:
                raise SurveyError(
                    f"The visits have the quantity {name!r}. WATex "
                    f"corrects {', '.join(RULES)}."
                )
            if name not in frame:
                log.append(f"The records have no `{name}`.")
        if not known:
            raise SurveyError(
                "No probe of the visits is in the records."
            )
        out = frame.copy()
        grades = pd.DataFrame({"date": frame["date"]})
        rows: list[dict[str, Any]] = []
        self.adjusted_ = self.removed_ = 0
        for name in known:
            part = notes[notes["quantity"] == name]
            values, words, errors = self._correct(
                name, frame["date"], frame[name].to_numpy(float), part
            )
            rows += errors
            was = frame[name].to_numpy(float)
            gone = np.isfinite(was) & np.isnan(values)
            moved = np.isfinite(values) & (values != was)
            self.adjusted_ += int(moved.sum())
            self.removed_ += int(gone.sum())
            out[name], grades[name] = values, words
        self.errors_ = pd.DataFrame(rows, columns=_ERRORS)
        self.visits_ = int(notes["date"].nunique())
        self.data_, self.corrected_ = frame, out
        self.grades_ = grades
        self.ratings_ = self._share(known)
        self._tell(known, log)
        out.attrs["log"] = list(log)
        return self._finish(log)

    def to_frame(self) -> pd.DataFrame:
        """Return a copy of ``errors_``.

        Returns
        -------
        DataFrame
            One row for each probe and visit.
        """
        self._check_fitted()
        return self.errors_.copy()

    @with_docs(SHARED_DOCS)
    def plot(
        self, sensor: str | None = None, *, ax: Axes | None = None
    ) -> Axes:
        """Draw a probe before and after the correction.

        Parameters
        ----------
        sensor : str, optional
            Column to draw. By default, the one with the largest
            error against what is accepted.
        %(ax)s

        Returns
        -------
        matplotlib Axes
        """
        from ._plot import plot_correction

        self._check_fitted()
        if sensor is None:
            size = [
                abs(r.total) / RULES[r.quantity].steps[0]
                for r in self.errors_.itertuples()
            ]
            sensor = self.errors_["quantity"].iloc[
                int(np.nanargmax(size))
            ]
        return plot_correction(self, sensor, ax)

    def _correct(
        self,
        name: str,
        date: pd.Series,
        values: NDArray,
        visits: pd.DataFrame,
    ) -> tuple[NDArray, NDArray, list[dict[str, Any]]]:
        """Spread the error of each visit back to the one before."""
        rule = RULES[name]
        out = values.copy()
        words = np.full(len(values), OPEN, dtype=object)
        start = date.iloc[0]
        rows = []
        for when, part in visits.groupby("date"):
            dirt, drift, least = _find_errors(part, rule)
            total = abs(dirt) + abs(drift)
            accepted = total <= rule.steps[0] or least
            fix = self.always or not accepted
            inside = (date > start) & (date <= when)
            if start == date.iloc[0]:
                inside |= date == start
            inside = inside.to_numpy()
            length = max(when - start, pd.Timedelta("1s"))
            share = ((date[inside] - start) / length).to_numpy(float)
            size = total * share
            word = np.array(RATINGS, dtype=object)[
                np.searchsorted(rule.steps, size, side="left")
            ]
            if least:
                word[:] = RATINGS[0]
            if fix:
                move = (dirt + drift) * share
                here = values[inside]
                here = (
                    here * (1 + move) if rule.relative else here + move
                )
                far = size > rule.most
                here[far] = np.nan
                word[far] = REMOVED
                out[inside] = here
            words[inside] = word
            rows.append(
                {
                    "date": when,
                    "quantity": name,
                    "fouling": dirt,
                    "drift": drift,
                    "total": dirt + drift,
                    "rating": RATINGS[0]
                    if least
                    else RATINGS[
                        int(np.searchsorted(rule.steps, total))
                    ],
                    "corrected": fix,
                }
            )
            start = when
        words[np.isnan(values)] = ""
        return out, words, rows

    def _share(self, names: list[str]) -> pd.DataFrame:
        order = [*RATINGS, REMOVED, OPEN]
        rows = {}
        for name in names:
            words = self.grades_[name]
            words = words[words != ""]
            part = 100 * words.value_counts(normalize=True)
            rows[name] = part.reindex(order, fill_value=0.0)
        return pd.DataFrame(rows).T.rename_axis("quantity")

    def _tell(self, names: list[str], log: list[str]) -> None:
        log.append(
            "WATex supposes that the probes were clean and calibrated "
            "on the first date of the record."
        )
        for name in names:
            part = self.errors_[self.errors_["quantity"] == name]
            worst = part.loc[part["total"].abs().idxmax()]
            rule = RULES[name]
            size = (
                f"{short(100 * worst['total'])} %"
                if rule.relative
                else short(worst["total"])
            )
            log.append(
                f"`{name}`: the largest correction is {size}, at the "
                f"visit of {worst['date']:%Y-%m-%d}."
            )
        late = (self.grades_[names] == OPEN).to_numpy().any()
        if late:
            log.append(
                "The values after the last visit are not rated or "
                "corrected yet."
            )


def _find_errors(
    part: pd.DataFrame, rule: Rule
) -> tuple[float, float, bool]:
    """Return the fouling, the drift, and if both are too small."""
    change = part["after"] - part["before"]
    river = part["field_after"] - part["field_before"]
    change = change - river.fillna(0.0)
    drift = part["standard"] - part["reading"]
    absolute = change.abs().max(), drift.abs().max()
    absolute = float(np.nansum(absolute))
    if rule.relative:
        change = change / part["before"]
        drift = drift / part["reading"]
    found = [
        float(v.mean()) if v.notna().any() else 0.0
        for v in (change, drift)
    ]
    return found[0], found[1], bool(absolute <= rule.least)


def _read_visits(
    visits: SurveyLike, site: str | None, log: list[str]
) -> pd.DataFrame:
    table, _ = read_table(visits)
    table = table.rename(columns=lambda c: str(c).strip().lower())
    if site is not None and "site" in table:
        table = table[table["site"].astype(str) == site]
    absent = [n for n in ("date", "quantity") if n not in table]
    if absent:
        raise SurveyError(
            f"The visits have no column {' or '.join(absent)}. "
            "Columns are: " + ", ".join(map(str, table.columns)) + "."
        )
    out = pd.DataFrame(
        {
            "date": to_dates(table["date"], None, []),
            "quantity": table["quantity"]
            .astype(str)
            .str.strip()
            .str.lower(),
        }
    )
    for name in _NUMBERS:
        values = table.get(name, pd.Series(np.nan, index=table.index))
        out[name] = pd.to_numeric(values, errors="coerce")
    pairs = out["before"].notna() & out["after"].notna()
    pairs |= out["standard"].notna() & out["reading"].notna()
    if (~pairs).any():
        log.append(
            f"{int((~pairs).sum())} row(s) of the visits have neither "
            "`before` and `after`, nor `standard` and `reading`."
        )
    out = out[pairs & out["date"].notna()]
    zero = (out["before"] <= 0) | (out["reading"] <= 0)
    relative = out["quantity"].map(
        lambda n: n in RULES and RULES[n].relative
    )
    if (zero & relative).any():
        # A part of zero says nothing.
        out.loc[relative & (out["before"] <= 0), "before"] = np.nan
        out.loc[relative & (out["reading"] <= 0), "reading"] = np.nan
        log.append(
            "A reading of 0 cannot be corrected by a part: use a "
            "solution that is not zero."
        )
    if out.empty:
        raise SurveyError("No visit has a pair of readings.")
    return out.sort_values("date").reset_index(drop=True)
