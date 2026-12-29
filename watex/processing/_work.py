"""The data between two steps, and the list of the steps."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from numbers import Integral, Real
from typing import Any

import numpy as np
import pandas as pd

from ..api.typing import NDArray
from ..compat.sklearn import Interval, StrOptions, check_params
from ..exceptions import SurveyError, ValidationError
from ..survey import (
    ElectricalSurvey,
    SpectralSurvey,
    SpreadSpectrumSurvey,
)
from ..utils.validation import check_option

POLES = ("a", "b", "m", "n")
DEPTHS = tuple(f"{pole}_depth" for pole in POLES)
ASIDE = tuple(f"{pole}_aside" for pole in POLES)
#: What can be processed, and its name for a person.
KINDS = {
    "sounding": "Sounding (VES)",
    "profile": "Profile (ERP)",
    "line": "Line (ERT or IP)",
    "spectral": "Line at several frequencies (SIP)",
    "recordings": "Recordings (SSIP)",
}
#: Families of steps, in the order of the work.
GROUPS = ("Edit", "Reject", "Correct", "Smooth", "Errors")


@dataclass
class Work:
    """Data between two steps.

    A step reads and changes this object. It has a copy, so it can
    change everything in place, except ``recordings``.

    Attributes
    ----------
    kind : str
        One of ``KINDS``.
    table : DataFrame
        One row for each measurement, numbered from 0. ``use`` is
        False for a rejected one: it stays in the table, so that the
        person sees it and can take it back.

        - sounding: ``ab2``, ``mn2`` (m), ``resistivity`` (ohm.m);
        - profile: ``station`` (m), ``resistivity``;
        - lines: ``a``, ``b``, ``m``, ``n`` (m, NaN if far),
          ``resistance`` (ohm), ``resistivity``, and what the file
          has of ``phase`` (mrad, negative), ``chargeability``
          (mV/V), ``error`` (part of the value), ``phase_error``.
    topography : DataFrame or None
        ``x`` and ``elevation`` of a line.
    spectra : dict or None
        For ``"spectral"``: ``frequency`` (Hz), and ``resistance``,
        ``phase`` and, if known, ``phase_error``, arrays with one row
        for each measurement and one column for each frequency.
    recordings : SpreadSpectrumSurvey or None
        For ``"recordings"``. The table is calculated from them. A
        step gives a new object here, it never changes this one.
    known : dict
        Zones and borders of the ground that the file of a line gives.
    coordinates : DataFrame or None
        Places on the Earth that the file of a line gives.
    note : str
        What the last step did.
    """

    kind: str
    table: pd.DataFrame
    topography: pd.DataFrame | None = None
    spectra: dict[str, NDArray] | None = None
    recordings: SpreadSpectrumSurvey | None = None
    frequency: float | None = None
    log: list[str] = field(default_factory=list)
    known: dict[str, Any] = field(default_factory=dict)
    coordinates: pd.DataFrame | None = None
    note: str = ""

    @property
    def use(self) -> NDArray[np.bool_]:
        return self.table["use"].to_numpy(dtype=bool)

    @property
    def is_line(self) -> bool:
        return self.kind in ("line", "spectral", "recordings")

    @property
    def is_buried(self) -> bool:
        """Say if some electrodes are in boreholes."""
        names = [name for name in DEPTHS if name in self.table]
        return bool((self.table[names] > 0).any(axis=None))

    def copy(self) -> Work:
        """Return the same data, that can be changed alone."""
        spectra = self.spectra and {
            name: values.copy()
            for name, values in self.spectra.items()
        }
        return replace(
            self,
            table=self.table.copy(),
            spectra=spectra,
            log=list(self.log),
        )

    def same_values(self, other: Work) -> bool:
        """Say if only ``use`` can differ from another state."""
        spectra = [w.spectra or {} for w in (self, other)]
        return (
            self.recordings is other.recordings
            and _same(self.topography, other.topography)
            and _same(
                self.table.drop(columns="use"),
                other.table.drop(columns="use"),
            )
            and spectra[0].keys() == spectra[1].keys()
            and all(
                np.array_equal(v, spectra[1][k], equal_nan=True)
                for k, v in spectra[0].items()
            )
        )

    def at_frequency(self, frequency: float) -> Work:
        """Return the line at the nearest frequency, to look at it."""
        if self.spectra is None:
            raise ValidationError(
                "`frequency` is for data at several frequencies."
            )
        band = self.spectra["frequency"]
        place = int(np.abs(np.log(band / frequency)).argmin())
        values = {
            name: array[:, place]
            for name, array in self.spectra.items()
            if name != "frequency"
        }
        table = self.table[_poles(self.table)].assign(**values)
        table = ElectricalSurvey(table, self.topography).to_frame()
        return replace(
            self,
            kind="line",
            table=table.assign(use=self.use),
            spectra=None,
            frequency=float(band[place]),
        )

    def reject(self, rows: Any) -> int:
        """Stop using some rows, and return how many were used.

        ``rows`` has True for each row to reject, or their numbers.
        """
        before = self.use
        after = before.copy()
        after[np.asarray(rows)] = False
        self.table["use"] = after
        return int(before.sum() - after.sum())

    def survey(self) -> ElectricalSurvey:
        """Return the rows of a line as a survey, rejected ones too.

        It has the methods to use in a step: ``geometric_factor``,
        ``pseudo_position``, ``electrodes``.
        """
        table = self.table.drop(columns=["use", "resistivity"])
        out = ElectricalSurvey(table, self.topography)
        out.frequency = self.frequency
        out.log = list(self.log)
        out.known, out.coordinates = self.known, self.coordinates
        return out

    def build(self, *, all_rows: bool = False) -> Any:
        """Return the object that the methods of WATex read."""
        rows = np.ones(len(self.table), bool) if all_rows else self.use
        if not rows.any():
            raise ValidationError("No measurement is left in use.")
        if self.kind in ("sounding", "profile"):
            out = self.table[rows].drop(columns="use")
            if "mn2" in out and out["mn2"].isna().any():
                out = out.drop(columns="mn2")
            return out.reset_index(drop=True)
        if self.kind == "line":
            return self.survey().select(rows)
        if self.kind == "spectral":
            return self._build_spectral().select(rows)
        return drop_channels(self.recordings, self.table[~rows])

    def _build_spectral(self) -> SpectralSurvey:
        table = self.table[_poles(self.table)]
        surveys = {}
        for i, frequency in enumerate(self.spectra["frequency"]):
            values = {
                name: array[:, i]
                for name, array in self.spectra.items()
                if name != "frequency"
            }
            survey = ElectricalSurvey(
                table.assign(**values), self.topography
            )
            survey.frequency = float(frequency)
            surveys[float(frequency)] = survey
        out = SpectralSurvey(surveys)
        for survey in out.surveys:
            survey.known = self.known
            survey.coordinates = self.coordinates
        out.log = list(self.log)
        return out

    def settle(self, before: Work) -> None:
        """Make the parts agree after a step.

        A step can change the resistance or the resistivity, move the
        electrodes, or remove rows. The rest follows here.
        """
        if self.kind == "recordings":
            if self.recordings is not before.recordings:
                self._read_recordings()
            elif len(self.table) != len(before.table):
                raise RuntimeError("Recordings can only be rejected.")
            return
        rows = self.table.index.to_numpy()
        same = len(rows) == len(before.table)
        self.table = self.table.reset_index(drop=True)
        self.table["use"] = self.table["use"].astype(bool)
        if self.kind == "spectral":
            size = len(self.spectra["resistance"])
            if size != len(rows):
                for name in set(self.spectra) - {"frequency"}:
                    self.spectra[name] = self.spectra[name][rows]
            use = self.table["use"]
            self.table = spectral_table(self._build_spectral())
            self.table["use"] = use
        elif self.kind == "line":
            given = self.table
            if same and _changed(given, before.table, "resistivity"):
                if not _changed(given, before.table, "resistance"):
                    given = given.drop(columns="resistance")
            if "resistance" in given:
                given = given.drop(columns="resistivity")
            new = ElectricalSurvey(
                given.drop(columns="use"), self.topography
            ).to_frame()
            self.table = new[
                [c for c in self.table if c in new]
            ].assign(use=given["use"])

    def _read_recordings(self) -> None:
        """Calculate the table, and keep what was rejected."""
        lost = _channels(self.table[~self.use])
        self.table = recordings_table(self.recordings)
        self.table["use"] = [
            key not in lost for key in _keys(self.table)
        ]


def _poles(table: pd.DataFrame) -> list[str]:
    """Return the columns that place the electrodes."""
    return [
        name for name in (*POLES, *DEPTHS, *ASIDE) if name in table
    ]


def _same(one: Any, other: Any) -> bool:
    if one is None or other is None:
        return one is other
    return one is other or one.equals(other)


def _changed(after, before, name: str) -> bool:
    return name in after and not np.array_equal(
        after[name], before[name], equal_nan=True
    )


def spectral_table(survey: SpectralSurvey) -> pd.DataFrame:
    """Return one row for each measurement, with a middle phase."""
    middle = survey.surveys[len(survey.surveys) // 2]
    table = middle.with_data(phase=np.median(survey.phase, axis=1))
    return table.to_frame()


def recordings_table(survey: SpreadSpectrumSurvey) -> pd.DataFrame:
    """Return the resistance and the phase of each channel."""
    from ._spread import SpreadSpectrumProcessor

    found = SpreadSpectrumProcessor().fit(survey).table_
    # For a survey, a far electrode has no position.
    found = found.replace([np.inf, -np.inf], np.nan)
    return ElectricalSurvey(found, survey.topography).to_frame()


def _keys(table: pd.DataFrame) -> list[tuple]:
    values = table[["a", "m", "n"]].round(3).to_numpy()
    return list(map(tuple, values))


def _channels(table: pd.DataFrame) -> set[tuple]:
    return set(_keys(table))


def drop_channels(
    survey: SpreadSpectrumSurvey, rows: pd.DataFrame
) -> SpreadSpectrumSurvey:
    """Return the recordings without the measurements of ``rows``."""
    if rows.empty:
        return survey
    lost, shots = _channels(rows), []
    for shot in survey.shots:
        a = round(shot.a, 3)
        places = np.round(np.column_stack([shot.m, shot.n]), 3)
        keep = np.array([(a, m, n) not in lost for m, n in places])
        if keep.any():
            shots.append(
                replace(
                    shot,
                    m=shot.m[keep],
                    n=shot.n[keep],
                    voltage=shot.voltage[keep],
                )
            )
    out = SpreadSpectrumSurvey(shots, survey.topography)
    out.log = list(survey.log)
    return out


@dataclass(frozen=True)
class Option:
    """One option of a step.

    It says what is allowed, and gives a window what it needs to show
    it, so no other code is needed for a new step.

    Parameters
    ----------
    name, title : str
        Name in Python, and short text for a person.
    default : object
        None means "found from the data", and ``empty`` says so.
    type : {"number", "whole", "choice", "yes", "text", "rows"}
        ``"text"`` can hold several numbers, such as ``"10, 45"``.
        ``"rows"`` is a list of row numbers, not shown in a window.
    low, high : float, optional
        Limits, both allowed.
    choices : dict, optional
        ``{value: text}``.
    unit, tip, empty : str
        Unit, explanation in one or two sentences, and the text of an
        empty box.
    """

    name: str
    title: str
    default: Any = None
    type: str = "number"
    low: float | None = None
    high: float | None = None
    choices: Mapping[str, str] | None = None
    unit: str = ""
    tip: str = ""
    empty: str = ""

    @property
    def rules(self) -> Any:
        """Rules for :func:`watex.compat.sklearn.check_params`."""
        out: list[Any]
        if self.type in ("number", "whole"):
            real = Real if self.type == "number" else Integral
            left, right = self.low is not None, self.high is not None
            closed = {
                (True, True): "both",
                (True, False): "left",
                (False, True): "right",
                (False, False): "neither",
            }[left, right]
            out = [Interval(real, self.low, self.high, closed=closed)]
        elif self.type == "choice":
            out = [StrOptions(set(self.choices))]
        elif self.type == "yes":
            out = ["boolean"]
        elif self.type == "text":
            out = [str]
        else:
            return "no_validation"
        return [*out, None] if self.default is None else out


@dataclass(frozen=True)
class Step:
    """One way to change the data. See :func:`step`."""

    name: str
    title: str
    group: str
    kinds: tuple[str, ...]
    options: tuple[Option, ...]
    tip: str
    run: Callable[..., str]
    needs: tuple[str, ...] = ()
    hidden: bool = False
    when: Callable[[Work], bool] | None = None

    def fits(self, work: Work) -> bool:
        """Say if the data can take this step."""
        return (
            work.kind in self.kinds
            and (
                not self.needs
                or any(c in work.table for c in self.needs)
            )
            and (self.when is None or bool(self.when(work)))
        )

    def check(self, given: Mapping[str, Any]) -> dict[str, Any]:
        """Return all the options, and refuse wrong ones."""
        names = [option.name for option in self.options]
        for name in given:
            check_option(name, names or ["no option"], self.name)
        out = {
            o.name: given.get(o.name, o.default) for o in self.options
        }
        check_params({o.name: o.rules for o in self.options}, out)
        return out


STEPS: dict[str, Step] = {}


def step(
    name: str,
    title: str,
    *,
    group: str,
    kinds: tuple[str, ...],
    options: tuple[Option, ...] = (),
    needs: tuple[str, ...] = (),
    hidden: bool = False,
    when: Callable[[Work], bool] | None = None,
) -> Callable[[Callable[..., str]], Callable[..., str]]:
    """Add a step to the list.

    The function gets a :class:`Work` that it changes, then the
    options by name. It returns one sentence that says what it did,
    with numbers. The first paragraph of its docstring is the
    explanation that the person reads.

    Parameters
    ----------
    name, title : str
        Name in Python, such as ``"spikes"``, and text of the menu.
    group : str
        One of ``GROUPS``.
    kinds : tuple of str
        The kinds of data that it can change, of ``KINDS``.
    options : tuple of Option
    needs : tuple of str
        Columns of which at least one must be there.
    hidden : bool
        True for a change made with the mouse or in the table.
    when : callable, optional
        Gets the data, and says if they have what the step needs.
    """
    if group not in GROUPS or not set(kinds) <= set(KINDS):
        raise ValueError(f"Wrong group or kind in the step {name!r}")

    def add(run: Callable[..., str]) -> Callable[..., str]:
        if name in STEPS:
            raise ValueError(f"Two steps are named {name!r}")
        first = (run.__doc__ or "").strip().split("\n\n")[0]
        tip = " ".join(first.split())
        STEPS[name] = Step(
            *(name, title, group, kinds, options),
            *(tip, run, needs, hidden, when),
        )
        return run

    return add


def run_step(
    work: Work, name: str, options: Mapping[str, Any]
) -> tuple[Work, dict[str, Any], str]:
    """Return the data after a step, its options, and its note."""
    fitting = [s.name for s in STEPS.values() if s.fits(work)]
    if name in STEPS and name not in fitting:
        raise ValidationError(
            f"The step {name!r} does not work on this data: "
            f"{KINDS[work.kind]}. Steps: {', '.join(fitting)}."
        )
    check_option(name, fitting, "step")
    chosen = STEPS[name].check(options)
    after = work.copy()
    note = STEPS[name].run(after, **chosen)
    if len(after.table) == 0:
        raise SurveyError(f"{name!r} would leave no measurement.")
    after.settle(work)
    after.note = note
    return after, chosen, note
