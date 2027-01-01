from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.registry import register
from ..api.typing import NDArray, SurveyLike
from ..base import BaseSurveyModel
from ..compat.sklearn import FRACTION, SEED, StrOptions, whole_from
from ..decorators import with_docs
from ..exceptions import ValidationError
from ..utils.validation import check_option
from ..water._limits import PH_RANGE
from ..water._source import LIMITS
from ..water._treatment import METHODS, OPTIONS, SCALES

if TYPE_CHECKING:
    from matplotlib.axes import Axes

#: The sources say "more than 50" and "more than 80 percent". The
#: upper ends are a choice of WATex.
_UP_TO = {50: 80.0, 80: 95.0}
_KILL = ("ultraviolet light", "chlorination", "boiling")
#: These need a clear water, without iron and manganese.
_FRAGILE = (
    "activated alumina",
    "anion exchange",
    "cation exchange",
    "reverse osmosis",
)
_OPENERS = ("aeration and filtration", "coagulation and filtration")
_CLEAR = ("coagulation and filtration", "settling and filtration")
_LIMESTONE, _ACID = "limestone filter", "acid or carbon dioxide"
_RO = "reverse osmosis"
#: Turbidity above which a disinfection cannot be counted (NTU).
_CLOUDY = 5.0
#: Order of the steps in a proposed train.
_ORDER = (
    "settling and filtration",
    "aeration and filtration",
    _LIMESTONE,
    "coagulation and filtration",
    "lime softening",
    "biological treatment",
    "activated alumina",
    "bone char filter",
    "anion exchange",
    "cation exchange",
    _RO,
    _ACID,
    "ultraviolet light",
    "chlorination",
)
_COLUMNS = (
    "site",
    "substance",
    "raw",
    "treated",
    "low",
    "high",
    "limit",
    "chance",
    "enough",
)


@register(
    "treatment.train",
    summary="Quality after several treatments in a row",
    status="experimental",
    assumptions=(
        "Each step removes its usual part, whatever the steps before. "
        "The removals of two steps are independent."
    ),
)
@with_docs(SHARED_DOCS)
class TreatmentTrain(BaseSurveyModel):
    """Calculate the water after several treatments in a row.

    One treatment is often not enough for a difficult water, such as
    the water of a mine. This method follows each substance through
    the steps, with the usual removals of the World Health
    Organization or with those of your own pilot.

    Parameters
    ----------
    steps : sequence of str
        Treatments, from the raw water to the tank:
        ``["coagulation and filtration", "activated alumina",
        "chlorination"]``. The names are those of
        :meth:`WaterQuality.treatment`. A new name is possible if
        ``removals`` has it.
    removals : dict, optional
        Your measured removals in percent, a number or a range:
        ``{"activated alumina": {"arsenic": (88, 94)}}``. They replace
        those of the books for these substances.
    recovery : dict, optional
        Part of the water that each step keeps, from 0 to 1:
        ``{"reverse osmosis": 0.75}``. The rest is a waste.
    use : {"drinking", "irrigation", "livestock"}, default="drinking"
        Limits to reach.
    limits : dict, optional
        Your own limits (mg/L), for the substances you name.
    confidence : float, default=0.9
        Chance asked to say that a limit is reached.
    draws : int, default=2000
        Number of random removals.
    random_state : int or None, default=0
        Fix it to get the same result at each run.
    %(verbose)s

    Attributes
    ----------
    table_ : DataFrame
        One row for each site and each substance with a limit:
        ``raw``; ``treated``, the usual value at the end; ``low`` and
        ``high``, which hold 90 percent of the draws; ``limit``;
        ``chance`` to be under it, NaN if it is not known; and
        ``enough``: ``"yes"``, ``"no"``, or ``"to test"`` if a step
        acts on it but no figure
        was published.
    steps_ : DataFrame
        Usual value after each step, one row for each site and step.
    waste_ : DataFrame
        For each step with a ``recovery``, the part of the raw water
        that leaves as waste, and what it contains (mg/L).
    status_ : ndarray of str
        For each site: ``"enough"``, ``"to test"`` or
        ``"not enough"``.
    recovery_ : float
        Part of the raw water that reaches the tank. NaN if the
        recovery of a reverse osmosis is not given.
    site_ : ndarray of str
        Name of each water.

    Notes
    -----
    The World Health Organization gives a removal as "more than 50"
    or "more than 80 percent". WATex draws between 50 and 80, and
    between 80 and 95. It also keeps the lowest value that a good
    plant reaches. A disinfection is counted only in a water below 5
    NTU, or after a filtration.

    ``"enough"`` is a reason to build a pilot, never a proof that
    people can drink the water.

    Examples
    --------
    >>> import pandas as pd
    >>> import watex as wx
    >>> pit = pd.DataFrame({"site": ["Pit"], "As (µg/L)": [60]})
    >>> one = wx.TreatmentTrain(["activated alumina"]).fit(pit)
    >>> one.table_["enough"].item()
    'no'
    >>> two = wx.TreatmentTrain(
    ...     ["coagulation and filtration", "activated alumina"]
    ... ).fit(pit)
    >>> two.table_["enough"].item()
    'yes'
    """

    _kind = "Treatment train"
    _results = {"site": "", "status": "", "recovery": ""}
    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "steps": ["array-like"],
        "removals": [Mapping, None],
        "recovery": [Mapping, None],
        "use": [StrOptions(tuple(LIMITS))],
        "limits": [Mapping, None],
        "confidence": FRACTION,
        "draws": [whole_from(100)],
        "random_state": SEED,
    }

    def __init__(
        self,
        steps: Sequence[str],
        *,
        removals: Mapping[str, Mapping[str, Any]] | None = None,
        recovery: Mapping[str, float] | None = None,
        use: str = "drinking",
        limits: Mapping[str, float] | None = None,
        confidence: float = 0.9,
        draws: int = 2000,
        random_state: int | None = 0,
        verbose: int | bool | None = None,
    ) -> None:
        self.steps = steps
        self.removals = removals
        self.recovery = recovery
        self.use = use
        self.limits = limits
        self.confidence = confidence
        self.draws = draws
        self.random_state = random_state
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        data: Any,
        *,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> TreatmentTrain:
        """Follow the water through the steps.

        Parameters
        ----------
        data : WaterSource, WaterQuality, DataFrame or path
            The raw water. From a :class:`~watex.WaterSource`, the
            values to plan for are taken.
        %(columns)s
        %(sheet)s

        Returns
        -------
        TreatmentTrain
            The fitted object.
        """
        check_option(self.use, LIMITS, "use")
        steps = self._read_steps()
        kept = self._read_recovery(steps)
        log: list[str] = []
        frame, limits = _read(data, columns, sheet, log)
        limits = {
            **LIMITS[self.use],
            **limits,
            **(self.limits or {}),
        }
        self._check_order(steps, frame, log)
        random = np.random.default_rng(self.random_state)
        rows, after, waste = [], [], []
        self.site_ = frame["site"].to_numpy(dtype=object)
        for i, site in enumerate(self.site_):
            raw = frame.drop(columns="site").iloc[i].dropna()
            lines, path, lost = self._follow(
                raw.to_dict(), steps, kept, limits, random, log
            )
            rows += [{"site": site, **line} for line in lines]
            after += [{"site": site, **line} for line in path]
            waste += [{"site": site, **line} for line in lost]
        if not rows:
            raise ValidationError(
                "No substance of your water has a limit for "
                f"{self.use}. Give one with `limits`."
            )
        self.table_ = pd.DataFrame(rows, columns=_COLUMNS)
        self.steps_ = pd.DataFrame(after)
        self.waste_ = pd.DataFrame(
            waste, columns=None if waste else ["site", "step", "part"]
        )
        self.status_ = np.array(
            [
                _status(
                    self.table_[self.table_["site"] == s]["enough"]
                )
                for s in self.site_
            ],
            dtype=object,
        )
        without = _without(self.table_, self.removals)
        if without:
            log.append(_nothing(without))
        self.recovery_ = float(np.prod([kept[s] for s in steps]))
        if np.isnan(self.recovery_):
            log.append(
                "A reverse osmosis rejects a large part of the water. "
                "Give its `recovery` to know how much."
            )
        if self.use == "drinking" and not set(steps) & set(_KILL):
            log.append(
                "No step kills the germs. Disinfect a water that "
                "people drink."
            )
        return self._finish(list(dict.fromkeys(log)))

    @staticmethod
    def propose(
        data: Any,
        *,
        scale: str = "village",
        most: int = 4,
        use: str = "drinking",
        limits: Mapping[str, float] | None = None,
        removals: Mapping[str, Mapping[str, Any]] | None = None,
        show: int = 5,
    ) -> pd.DataFrame:
        """Compare all the trains of some steps, for one water.

        Parameters
        ----------
        data : WaterSource, WaterQuality, DataFrame or path
            The raw water. Only its first row is used.
        scale : {"home", "village", "plant"}, default="village"
            Largest installation to propose.
        most : int, default=4
            Most steps before the disinfection.
        use : str, default="drinking"
            Limits to reach: ``"drinking"``, ``"irrigation"`` or
            ``"livestock"``.
        limits, removals : dict, optional
            As for the class.
        show : int, default=5
            Number of trains to return.

        Returns
        -------
        DataFrame
            One row for each train, the best first: ``steps``;
            ``chance``, the smallest one of its substances;
            ``not_enough`` and ``to_test``, the substances that are a
            problem; and ``effort``, which grows with the work of the
            operator. ``attrs["log"]`` names the substances that no
            known treatment removes.

        Examples
        --------
        >>> import watex as wx
        >>> pit = {"site": ["Pit"], "As (µg/L)": [60]}
        >>> import pandas as pd
        >>> found = wx.TreatmentTrain.propose(pd.DataFrame(pit))
        >>> found["steps"][0]
        'coagulation and filtration + activated alumina + chlorination'
        """
        check_option(scale, SCALES, "scale")
        check_option(use, LIMITS, "use")
        frame, own = _read(data, None, None, [])
        frame = frame.iloc[:1]
        known = {**LIMITS[use], **own, **(limits or {})}
        over = [
            n
            for n in frame
            if n in known and frame[n].iloc[0] > known[n]
        ]
        if "ph" in frame and frame["ph"].iloc[0] < PH_RANGE[0]:
            over.append("ph")
        allowed = SCALES[: SCALES.index(scale) + 1]
        useful = {m for n in over for m in OPTIONS.get(n, {})}
        useful |= set(removals or {})
        if "ph" in over:
            useful.add(_LIMESTONE)
        pool = [
            m
            for m in _ORDER
            if m in useful
            and m not in _KILL
            and METHODS[m].scale in allowed
        ]
        last = ["chlorination"] if use == "drinking" else []
        rows = []
        for size in range(0 if last else 1, most + 1):
            for chosen in combinations(pool, size):
                steps = [*chosen, *last]
                model = TreatmentTrain(
                    steps,
                    removals=removals,
                    use=use,
                    limits={**own, **(limits or {})},
                    draws=400,
                )
                table = model.fit(frame).table_
                rows.append(_mark(steps, table))
        if not rows:
            raise ValidationError(
                "WATex knows no treatment for this water and this "
                "use. Nothing may be above its limit."
            )
        table = pd.DataFrame(rows).sort_values(
            ["bad", "doubt", "low", "effort", "size"], kind="stable"
        )
        names = ["steps", "chance", "not_enough", "to_test", "effort"]
        best = table[names].head(show).reset_index(drop=True)
        lines = model.table_
        without = _without(lines[lines["enough"] == "no"], removals)
        best.attrs["log"] = [_nothing(without)] if without else []
        return best

    def to_frame(self) -> pd.DataFrame:
        """Return a copy of ``table_``.

        Returns
        -------
        DataFrame
            One row for each site and each substance.
        """
        self._check_fitted()
        return self.table_.copy()

    @with_docs(SHARED_DOCS)
    def plot(
        self, site: str | None = None, *, ax: Axes | None = None
    ) -> Axes:
        """Draw each substance after each step, against its limit.

        Parameters
        ----------
        site : str, optional
            Water to draw. By default, the first one.
        %(ax)s

        Returns
        -------
        matplotlib Axes
        """
        from ._plot_reuse import plot_train

        self._check_fitted()
        site = self.site_[0] if site is None else site
        check_option(site, list(self.site_), "site")
        return plot_train(self, site, ax)

    def _read_steps(self) -> list[str]:
        if isinstance(self.steps, str) or not len(self.steps):
            raise ValidationError(
                "`steps` is a list of treatments, such as "
                "['coagulation and filtration', 'chlorination']."
            )
        own = self.removals or {}
        for name in self.steps:
            check_option(name, [*METHODS, *own], "steps")
        for name, table in own.items():
            for substance, part in table.items():
                low, high = _range(part)
                if not 0 <= low <= high <= 100:
                    raise ValidationError(
                        f"The removal of {substance!r} by {name!r} "
                        "is a percentage, or a range (low, high). "
                        f"Got {part!r}."
                    )
        return list(self.steps)

    def _read_recovery(self, steps: list[str]) -> dict[str, float]:
        given = dict(self.recovery or {})
        for name, part in given.items():
            check_option(name, steps, "recovery")
            if not 0 < part <= 1:
                raise ValidationError(
                    f"The recovery of {name!r} is between 0 and 1, "
                    f"got {part!r}."
                )
        return {
            s: given.get(s, np.nan if s == _RO else 1.0) for s in steps
        }

    def _check_order(
        self, steps: list[str], frame: pd.DataFrame, log: list[str]
    ) -> None:
        kill = [i for i, s in enumerate(steps) if s in _KILL]
        after = [s for s in steps[max(kill, default=0) :]]
        if kill and any(s not in _KILL for s in after):
            log.append(
                "The last disinfection is not at the end. Germs can "
                "come back in the steps after it."
            )
        fragile = [i for i, s in enumerate(steps) if s in _FRAGILE]
        if not fragile:
            return
        first = fragile[0]
        dirty = [
            n
            for n, most in (
                ("iron", 0.3),
                ("manganese", 0.08),
                ("turbidity", 4.0),
            )
            if n in frame and (frame[n] > most).any()
        ]
        if dirty and not set(steps[:first]) & {*_OPENERS, *_CLEAR}:
            log.append(
                f"{', '.join(dirty).capitalize()} will clog "
                f"{steps[first]!r}. Put a filtration before it."
            )

    def _follow(
        self,
        raw: dict[str, float],
        steps: list[str],
        kept: dict[str, float],
        limits: dict[str, float],
        random: np.random.Generator,
        log: list[str],
    ) -> tuple[list[dict], list[dict], list[dict]]:
        """Return the end, the path and the wastes of one water."""
        now = {
            n: np.full(self.draws, float(v)) for n, v in raw.items()
        }
        doubt: set[str] = set()
        cloudy = raw.get("turbidity", 0.0) > _CLOUDY
        path = [{"step": "raw water", **raw}]
        lost, left = [], 1.0
        for step in steps:
            before = dict(now)
            if step in _CLEAR:
                cloudy = False
            for name in now:
                if name == "ph":
                    if step in (_LIMESTONE, _ACID):
                        doubt.add("ph")
                    continue
                if name == "e_coli" and step in _KILL and cloudy:
                    log.append(
                        f"The water is too cloudy for {step!r}: "
                        "filter it first. Its effect is not counted."
                    )
                    continue
                part = self._removal(step, name, random)
                if part is None:
                    continue
                removed, least = part
                if removed is None:
                    doubt.add(name)
                    continue
                after = now[name] * (1 - removed / 100)
                floor = np.minimum(now[name], least)
                now[name] = np.maximum(after, floor)
            part = kept[step]
            if part < 1:
                left_out = {
                    n: float(
                        np.median(before[n] - part * now[n])
                        / (1 - part)
                    )
                    for n in now
                    if n not in ("ph", "e_coli", "turbidity")
                }
                lost.append(
                    {
                        "step": step,
                        "part": left * (1 - part),
                        **left_out,
                    }
                )
            left *= part
            path.append(
                {
                    "step": step,
                    **{n: float(np.median(v)) for n, v in now.items()},
                }
            )
        lines = [
            self._end(name, raw[name], now[name], limits, doubt)
            for name in now
            if name in ("ph", "e_coli") or name in limits
        ]
        if self.use != "drinking":
            lines = [
                line
                for line in lines
                if line["substance"] not in ("ph", "e_coli")
            ]
        return lines, path, lost

    def _removal(
        self, step: str, name: str, random: np.random.Generator
    ) -> tuple[NDArray | None, float] | None:
        """Return the percent removed and the least value reached.

        None when the step does nothing, and (None, 0) when it acts
        but nobody published how much.
        """
        own = (self.removals or {}).get(step, {})
        if name in own:
            low, high = _range(own[name])
            return random.uniform(low, high, self.draws), 0.0
        known = OPTIONS.get(name, {})
        if step not in known:
            return None
        usual, reached = known[step]
        if np.isnan(usual):
            return None, 0.0
        high = _UP_TO.get(usual, usual)
        least = 0.0 if np.isnan(reached) else reached
        return random.uniform(usual, high, self.draws), least

    def _end(
        self,
        name: str,
        raw: float,
        values: NDArray,
        limits: Mapping[str, float],
        doubt: set[str],
    ) -> dict[str, Any]:
        low, high = np.quantile(values, [0.05, 0.95])
        if name == "ph":
            good = PH_RANGE[0] <= raw <= PH_RANGE[1]
            chance, limit = float(good), PH_RANGE[raw > PH_RANGE[1]]
        elif name == "e_coli":
            # A count left below 1 in 100 mL is none.
            chance, limit = float((values < 1).mean()), 0.0
        else:
            limit = limits[name]
            chance = float((values <= limit).mean())
        enough = "yes" if chance >= self.confidence else "no"
        if enough == "no" and name in doubt:
            enough, chance = "to test", np.nan
        return {
            "substance": name,
            "raw": raw,
            "treated": float(np.median(values)),
            "low": float(low),
            "high": float(high),
            "limit": limit,
            "chance": chance,
            "enough": enough,
        }


def _read(
    data: Any,
    columns: Mapping[str, str] | None,
    sheet: str | int | None,
    log: list[str],
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Return the raw waters, and the limits that the user gave."""
    from ..io import read_water

    given = getattr(data, "limits", None)
    limits = dict(given) if isinstance(given, Mapping) else {}
    if hasattr(data, "design_"):
        return data.design_, limits
    if hasattr(data, "irrigation_"):
        return data.data_.reset_index(drop=True), limits
    source: SurveyLike = data
    frame = read_water(source, columns=columns, sheet=sheet)
    log += frame.attrs["log"]
    return frame.reset_index(drop=True), {}


def _range(part: Any) -> tuple[float, float]:
    """Return the two ends of a number or of a range."""
    ends = np.atleast_1d(np.asarray(part, dtype=float))
    if len(ends) not in (1, 2) or np.isnan(ends).any():
        raise ValidationError(
            f"Give a number, or a range (low, high). Got {part!r}."
        )
    return float(ends[0]), float(ends[-1])


def _without(table: pd.DataFrame, removals: Any) -> list[str]:
    """Return what is too high, and that no known step removes."""
    own = {n for part in (removals or {}).values() for n in part}
    over = table["substance"][table["raw"] > table["limit"]]
    return [
        n
        for n in dict.fromkeys(over)
        if n not in {"ph", *own}
        and not set(OPTIONS.get(n, {})) & {*_ORDER, *_KILL}
    ]


def _nothing(names: list[str]) -> str:
    return (
        f"No step of WATex removes {', '.join(names)}. Measure it "
        "on a pilot, and give it with `removals`."
    )


def _status(enough: pd.Series) -> str:
    if (enough == "no").any():
        return "not enough"
    return "to test" if (enough == "to test").any() else "enough"


def _mark(steps: list[str], table: pd.DataFrame) -> dict[str, Any]:
    """Return the line of one train, and what sorts it."""
    sure = table[table["enough"] != "to test"]
    bad = list(table["substance"][table["enough"] == "no"])
    doubt = list(table["substance"][table["enough"] == "to test"])
    chance = float(sure["chance"].min()) if len(sure) else np.nan
    return {
        "steps": " + ".join(steps),
        "chance": chance,
        "not_enough": ", ".join(bad),
        "to_test": ", ".join(doubt),
        "effort": sum(
            METHODS[s].effort if s in METHODS else 2 for s in steps
        ),
        "bad": len(bad),
        "doubt": len(doubt),
        "low": not chance >= 0.9,
        "size": len(steps),
    }
