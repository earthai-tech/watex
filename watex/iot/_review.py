from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd
from scipy.stats import beta

from ..api.docs import SHARED_DOCS
from ..api.registry import Reference, register
from ..api.typing import SurveyLike
from ..base import BaseSurveyModel
from ..compat.sklearn import DURATION, FRACTION
from ..decorators import with_docs
from ..exceptions import SurveyError
from ..io._river import to_dates
from ..io._table import read_table
from ._watch import WaterWatch

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_MONTH = pd.Timedelta(days=30)
_YES = ("true", "1", "1.0", "yes", "oui", "y", "o", "vrai")
_NO = ("false", "0", "0.0", "no", "non", "n", "faux")


@register(
    "iot.alert_review",
    summary="Events that the alerts saw or missed, and false alerts",
    status="stable",
    assumptions=(
        "The list of events is complete. An event that nobody knows "
        "makes a good alert look false."
    ),
    reference=Reference(
        authors=("Clopper, Charles J.", "Pearson, Egon S."),
        year=1934,
        title=(
            "The Use of Confidence or Fiducial Limits Illustrated in "
            "the Case of the Binomial"
        ),
        journal="Biometrika",
        volume="26",
        pages="404-413",
        doi="10.1093/biomet/26.4.404",
    ),
)
@with_docs(SHARED_DOCS)
class AlertReview(BaseSurveyModel):
    """Compare the alerts of a station with what really happened.

    A station that never gives a false alert may see nothing, and one
    that sees everything may cry every day. Both numbers are needed,
    with their range: ten events say little.

    Parameters
    ----------
    within : str, default="6h"
        Longest time after the end of an event for an alert that
        belongs to it, and after an alert for its sample.
    confidence : float, default=0.95
        Chance that a range holds the true part.
    %(verbose)s

    Attributes
    ----------
    table_ : DataFrame
        One row for each event: ``seen``, the ``delay`` of the alert
        in hours, and its ``state``.
    alerts_ : DataFrame
        The alerts, with ``event``, its row in ``table_`` or -1, and
        ``confirmed``, what the sample said if there is one.
    seen_, missed_ : int
        Number of events.
    false_alerts_ : int
        Alerts without an event.
    per_month_ : float
        False alerts in 30 days.
    delay_ : float
        Usual delay of an alert (hours).
    seen_low_, seen_high_ : float
        Range of the part of the events that such a station sees.
    confirmed_ : float
        Part of the sampled alerts that the laboratory confirmed. NaN
        without samples.
    confirmed_low_, confirmed_high_ : float
        Its range.

    Notes
    -----
    The range of a part is the one of Clopper and Pearson. With 10
    events all seen, the true part can still be 69 percent.

    An orange or a red alert counts, and not a grey one.

    Examples
    --------
    >>> import watex as wx
    >>> station = wx.simulate_station(90)
    >>> watch = wx.WaterWatch().fit(station.records)
    >>> review = wx.AlertReview()
    >>> review = review.fit(watch, station.events)
    >>> review.seen_ + review.missed_ == len(station.events)
    True
    """

    _kind = "Review of the alerts"
    _results = {
        "seen": "",
        "missed": "",
        "false_alerts": "",
        "per_month": "",
        "delay": "h",
        "seen_low": "",
        "seen_high": "",
        "confirmed": "",
    }
    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "within": DURATION,
        "confidence": FRACTION,
    }

    def __init__(
        self,
        *,
        within: str = "6h",
        confidence: float = 0.95,
        verbose: int | bool | None = None,
    ) -> None:
        self.within = within
        self.confidence = confidence
        self.verbose = verbose

    def fit(
        self,
        alerts: WaterWatch | SurveyLike,
        events: SurveyLike,
        *,
        samples: SurveyLike | None = None,
        period: tuple[Any, Any] | None = None,
    ) -> AlertReview:
        """Count what the alerts saw and missed.

        Parameters
        ----------
        alerts : WaterWatch, DataFrame or path
            A fitted :class:`WaterWatch`, or a table with ``start``,
            and if you have them ``end`` and ``state``.
        events : DataFrame or path
            What really happened: ``start``, and ``end`` if it is
            known.
        samples : DataFrame or path, optional
            Analyses of a laboratory: ``date`` and ``confirmed``,
            which is yes or no.
        period : (start, end), optional
            Dates between which the station worked. By default, those
            of the watch, or of the tables.

        Returns
        -------
        AlertReview
            The fitted object.
        """
        log: list[str] = []
        if isinstance(alerts, WaterWatch):
            alerts._check_fitted()
            dates = alerts.data_["date"]
            period = period or (dates.iloc[0], dates.iloc[-1])
            found = alerts.alerts_.copy()
        else:
            found = _read_spans(alerts, "alerts", empty=True)
        if "state" in found:
            found = found[found["state"] != "grey"]
        found = found.reset_index(drop=True)
        known = _read_spans(events, "events", empty=True)
        if period is None:
            both = pd.concat([found, known])
            if both.empty:
                raise SurveyError(
                    "Give `period`: the tables have no date."
                )
            period = both["start"].min(), both["end"].max()
            log.append(
                "The period is the one of the tables. Give "
                "`period` if the station worked longer."
            )
        start, end = (pd.Timestamp(p) for p in period)
        if not start < end:
            raise SurveyError("`period` must be (start, end).")
        inside = known["start"].between(start, end)
        if (~inside).any():
            log.append(
                f"{int((~inside).sum())} event(s) are outside the "
                "period, and were left out."
            )
        known = known[inside].reset_index(drop=True)
        late = pd.Timedelta(self.within)
        owner = np.full(len(found), -1)
        rows = []
        for i, event in enumerate(known.itertuples()):
            mine = (found["start"] <= event.end + late) & (
                found["end"] >= event.start
            )
            owner[mine.to_numpy() & (owner < 0)] = i
            part = found[mine]
            row = {"start": event.start, "end": event.end}
            row |= {"seen": bool(len(part)), "delay": np.nan}
            row["state"] = ""
            if len(part):
                wait = part["start"].iloc[0] - event.start
                row["delay"] = max(wait / pd.Timedelta("1h"), 0.0)
                if "state" in part:
                    worst = (part["state"] == "red").any()
                    row["state"] = "red" if worst else "orange"
            rows.append(row)
        self.table_ = pd.DataFrame(
            rows, columns=["start", "end", "seen", "delay", "state"]
        )
        found["event"] = owner
        self.seen_ = int(self.table_["seen"].sum())
        self.missed_ = len(known) - self.seen_
        self.false_alerts_ = int((owner < 0).sum())
        self.period_ = start, end
        self.per_month_ = float(
            self.false_alerts_ / ((end - start) / _MONTH)
        )
        delay = self.table_["delay"].dropna()
        self.delay_ = float(delay.median()) if len(delay) else np.nan
        self.seen_low_, self.seen_high_ = self._range(
            self.seen_, len(known)
        )
        self._confirm(found, samples, late, log)
        self.alerts_ = found
        if len(known) < 10:
            log.append(
                f"There are {len(known)} event(s). Look at the range: "
                "the part that is seen is not well known."
            )
        return self._finish(log)

    def to_frame(self) -> pd.DataFrame:
        """Return a copy of ``table_``.

        Returns
        -------
        DataFrame
            One row for each event.
        """
        self._check_fitted()
        return self.table_.copy()

    @with_docs(SHARED_DOCS)
    def plot(self, *, ax: Axes | None = None) -> Axes:
        """Draw the events and the alerts on a line of time.

        Parameters
        ----------
        %(ax)s

        Returns
        -------
        matplotlib Axes
        """
        from ._plot import plot_review

        self._check_fitted()
        return plot_review(self, ax)

    def _range(self, good: int, total: int) -> tuple[float, float]:
        if not total:
            return 0.0, 1.0
        rest = (1 - self.confidence) / 2
        bad = total - good
        low = beta.ppf(rest, good, bad + 1) if good else 0.0
        high = beta.ppf(1 - rest, good + 1, bad) if bad else 1.0
        return float(low), float(high)

    def _confirm(
        self,
        found: pd.DataFrame,
        samples: SurveyLike | None,
        late: pd.Timedelta,
        log: list[str],
    ) -> None:
        """Look for the sample of each alert."""
        said: list[Any] = [None] * len(found)
        if samples is not None:
            lab = _read_samples(samples)
            for i, row in enumerate(found.itertuples()):
                near = lab["date"].between(row.start, row.end + late)
                if near.any():
                    said[i] = bool(lab["confirmed"][near].any())
            left = sum(s is None for s in said)
            if left:
                log.append(
                    f"{left} alert(s) have no sample in the "
                    f"{self.within} that followed."
                )
        found["confirmed"] = pd.Series(said, dtype=object)
        known = [s for s in said if s is not None]
        good = sum(known)
        self.confirmed_ = good / len(known) if known else np.nan
        self.confirmed_low_, self.confirmed_high_ = (
            self._range(good, len(known))
            if known
            else (np.nan, np.nan)
        )


def _read_spans(
    data: SurveyLike, name: str, *, empty: bool
) -> pd.DataFrame:
    """Read a table with a start and an end."""
    if isinstance(data, pd.DataFrame) and data.empty and empty:
        none = pd.Series(dtype="datetime64[ns]")
        return pd.DataFrame({"start": none, "end": none})
    table, _ = read_table(data)
    table = table.rename(columns=lambda c: str(c).strip().lower())
    if "start" not in table and "date" in table:
        table = table.rename(columns={"date": "start"})
    if "start" not in table:
        raise SurveyError(
            f"The {name} have no column start. Columns are: "
            f"{', '.join(map(str, table.columns))}."
        )
    table["start"] = to_dates(table["start"], None, [])
    if "end" in table:
        table["end"] = to_dates(table["end"], None, [])
        table["end"] = table["end"].fillna(table["start"])
    else:
        table["end"] = table["start"]
    if (table["end"] < table["start"]).any():
        row = int(np.argmax(table["end"] < table["start"])) + 1
        raise SurveyError(
            f"Row {row} of the {name} ends before it starts."
        )
    return table.sort_values("start").reset_index(drop=True)


def _read_samples(data: SurveyLike) -> pd.DataFrame:
    table, _ = read_table(data)
    table = table.rename(columns=lambda c: str(c).strip().lower())
    absent = [n for n in ("date", "confirmed") if n not in table]
    if absent:
        raise SurveyError(
            f"The samples have no column {' or '.join(absent)}."
        )
    words = table["confirmed"].astype(str).str.strip().str.lower()
    wrong = ~words.isin((*_YES, *_NO))
    if wrong.any():
        raise SurveyError(
            f"`confirmed` is yes or no, got {words[wrong].iloc[0]!r}."
        )
    return pd.DataFrame(
        {
            "date": to_dates(table["date"], None, []),
            "confirmed": words.isin(_YES),
        }
    )
