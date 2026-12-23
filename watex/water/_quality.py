from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.registry import Reference, register
from ..api.typing import NDArray, SurveyLike
from ..base import BaseSurveyModel
from ..compat.sklearn import StrOptions
from ..decorators import with_docs
from ..exceptions import ValidationError
from ..io import read_water
from ..utils.chemistry import ANIONS, CATIONS, EQUIVALENT
from ..utils.validation import check_option
from ._limits import (
    ACCEPTABILITY,
    HEALTH,
    PH_RANGE,
    irrigation_table,
)
from ._treatment import SCALES, suggest

if TYPE_CHECKING:
    from matplotlib.axes import Axes

# Without one of these the balance means nothing.
_MAJOR = (
    "calcium",
    "magnesium",
    "sodium",
    "bicarbonate",
    "chloride",
    "sulfate",
)


@register(
    "water.quality",
    summary="Ionic balance, water type, drinking and farming limits",
    status="experimental",
    assumptions="Dissolved ions, analysed in the same sample.",
    reference=Reference(
        authors=("Piper, A. M.",),
        year=1944,
        title=(
            "A graphic procedure in the geochemical interpretation of "
            "water-analyses"
        ),
        journal="Transactions, American Geophysical Union",
        volume="25",
        pages="914-928",
        doi="10.1029/TR025i006p00914",
    ),
)
@with_docs(SHARED_DOCS)
class WaterQuality(BaseSurveyModel):
    """Check water analyses, and compare them with the limits.

    Parameters
    ----------
    unit : {"mg/L", "meq/L", "mmol/L"}, default="mg/L"
        Unit of the ions in your file. A unit in a column name has
        priority, for example ``"As (µg/L)"``.
    limits : dict, optional
        Your national limits for health, in mg/L. They replace those
        of the World Health Organization (WHO) for the substances you
        name: ``{"fluoride": 1.0}``.
    %(verbose)s

    Attributes
    ----------
    site_ : ndarray of str
        Name of each sample.
    status_ : ndarray of str
        ``"above a health limit"``, ``"poor acceptability"`` (taste,
        color, stains or scale) or ``"no limit passed"``. It covers
        only the substances in your file.
    water_type_ : ndarray of str
        Main cation and anion, such as ``"Ca-HCO3"``. ``"mixed"``
        replaces an ion if none makes half of the total.
    balance_error_ : ndarray
        Difference between cations and anions, in percent of their
        sum. NaN if a major ion is missing.
    tds_ : ndarray
        Dissolved solids (mg/L): measured, or else computed from the
        major ions.
    hardness_ : ndarray
        In mg/L of CaCO3.
    sar_ : ndarray
        Sodium adsorption ratio, for irrigation.
    ratios_ : DataFrame
        Every value divided by its limit.
    exceedances_ : DataFrame
        One row for each limit passed, the worst first.
    irrigation_ : DataFrame
        Restriction on use for each problem: ``"none"``,
        ``"moderate"`` or ``"severe"``; empty if unknown.
    milliequivalents_ : DataFrame
        The ions (meq/L).
    data_ : DataFrame
        The analyses, as WATex read them.
    fit_log_ : list of str
        What WATex decided, and what to check.

    Notes
    -----
    Drinking limits come from the WHO guidelines, fourth edition with
    its three addenda (2026). Irrigation limits come from Ayers and
    Westcot (1985), FAO paper 29. A chemical analysis alone never
    shows that water is safe: germs must be tested too.

    Examples
    --------
    >>> import pandas as pd
    >>> import watex as wx
    >>> lab = pd.DataFrame(
    ...     {
    ...         "site": ["F1", "F2"],
    ...         "Ca": [48, 60],
    ...         "Mg": [12, 18],
    ...         "Na": [14, 45],
    ...         "K": [2, 6],
    ...         "HCO3": [214, 150],
    ...         "Cl": [12, 85],
    ...         "SO4": [8, 25],
    ...         "NO3": [4, 92],
    ...     }
    ... )
    >>> water = wx.WaterQuality().fit(lab)
    >>> water.water_type_.tolist()
    ['Ca-HCO3', 'mixed-Cl']
    >>> water.exceedances_[["site", "substance", "ratio"]].round(2)
      site substance  ratio
    0   F2   nitrate   1.84
    1   F2  hardness   1.12
    """

    _kind = "Water quality"
    _reader = staticmethod(read_water)
    _results = {
        "site": "",
        "status": "",
        "water_type": "",
        "balance_error": "%",
        "tds": "mg/L",
        "hardness": "mg/L of CaCO3",
        "sar": "",
    }

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "unit": [StrOptions(["mg/L", "meq/L", "mmol/L"])],
        "limits": [Mapping, None],
    }

    def __init__(
        self,
        *,
        unit: str = "mg/L",
        limits: Mapping[str, float] | None = None,
        verbose: int | bool | None = None,
    ) -> None:
        self.unit = unit
        self.limits = limits
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        data: SurveyLike,
        *,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> WaterQuality:
        """Check the analyses and compare them with the limits.

        Parameters
        ----------
        %(data_survey)s
            One row for each sample.
        %(columns)s
        %(sheet)s

        Returns
        -------
        WaterQuality
            The fitted object.
        """
        health = self._health_limits()
        frame = read_water(
            data, unit=self.unit, columns=columns, sheet=sheet
        )
        log = list(frame.attrs["log"])
        ions = [n for n in EQUIVALENT if n in frame]
        meq = frame[ions] / pd.Series(EQUIVALENT)[ions]
        self.data_ = frame
        self.site_ = frame["site"].to_numpy(dtype=object)
        self.milliequivalents_ = meq.set_axis(self.site_)
        self.balance_error_ = _balance_error(meq)
        self._check_balance(log)
        self.water_type_ = _water_type(meq)
        self.tds_ = _solids(frame)
        calcium, magnesium, sodium = (
            _column(meq, n) for n in ("calcium", "magnesium", "sodium")
        )
        self.hardness_ = 50.04 * (calcium + magnesium)
        with np.errstate(divide="ignore", invalid="ignore"):
            self.sar_ = sodium / np.sqrt((calcium + magnesium) / 2)
        self.irrigation_ = irrigation_table(
            _column(frame, "conductivity") / 1000,
            self.tds_,
            self.sar_,
            _column(meq, "chloride"),
            _column(frame, "boron"),
        ).set_axis(self.site_)
        self.ratios_ = self._ratios(frame, health, log)
        passed = self._exceedances()
        self._passed = passed
        self.status_ = self._status(passed)
        self.exceedances_ = passed.reset_index(drop=True)
        if "e_coli" not in frame:
            log.append(
                "No E. coli count was given. Chemistry alone does not "
                "show that the water is safe to drink."
            )
        return self._finish(log)

    def _health_limits(self) -> dict[str, float]:
        given = dict(self.limits or {})
        for name, value in given.items():
            check_option(name, HEALTH, "limits")
            if not value > 0:
                raise ValidationError(
                    f"The limit of {name!r} must be greater than "
                    f"zero, got {value!r}."
                )
        return {**HEALTH, **given}

    def _check_balance(self, log: list[str]) -> None:
        error = np.abs(self.balance_error_)
        if np.isnan(error).any():
            log.append(
                f"{int(np.isnan(error).sum())} sample(s) lack a major "
                f"ion ({', '.join(_MAJOR)}), so their balance is "
                "unknown."
            )
        if (error > 10).any():
            log.append(
                "The ionic balance is wrong by more than 10% for "
                f"{_names(self.site_[error > 10])}. Check the units, "
                "or ask for a new analysis."
            )
        doubtful = (error > 5) & (error <= 10)
        if doubtful.any():
            log.append(
                "The ionic balance is wrong by 5 to 10% for "
                f"{_names(self.site_[doubtful])}. Use them with care."
            )

    def _ratios(
        self,
        frame: pd.DataFrame,
        health: dict[str, float],
        log: list[str],
    ) -> pd.DataFrame:
        """Return one row for each value compared with a limit."""
        values = frame.assign(hardness=self.hardness_, tds=self.tds_)
        below = frame.attrs["below"]
        rows: list[dict[str, Any]] = []
        for kind, limits in (
            ("health", health),
            ("acceptability", ACCEPTABILITY),
        ):
            for name, limit in limits.items():
                if name not in values:
                    continue
                too_coarse = {
                    i
                    for i, v in below.get(name, {}).items()
                    if v > limit
                }
                if too_coarse:
                    log.append(
                        f"The detection limit of {name!r} is above "
                        f"{limit:g} mg/L for "
                        f"{_names(self.site_[sorted(too_coarse)])}, "
                        "so it cannot be compared."
                    )
                rows += [
                    {
                        "row": i,
                        "substance": name,
                        "value": value,
                        "limit": limit,
                        "ratio": value / limit,
                        "kind": kind,
                    }
                    for i, value in enumerate(values[name])
                    if np.isfinite(value) and i not in too_coarse
                ]
        if "e_coli" in frame:
            rows += [
                {
                    "row": i,
                    "substance": "e_coli",
                    "value": value,
                    "limit": 0.0,
                    "ratio": np.inf if value > 0 else 0.0,
                    "kind": "health",
                }
                for i, value in enumerate(_counts(frame))
                if np.isfinite(value)
            ]
        if {"nitrate", "nitrite"} <= set(frame):
            # The two act together, so their ratios are added.
            total = (
                frame["nitrate"] / health["nitrate"]
                + frame["nitrite"] / health["nitrite"]
            )
            rows += [
                {
                    "row": i,
                    "substance": "nitrate + nitrite",
                    "value": value,
                    "limit": 1.0,
                    "ratio": value,
                    "kind": "health",
                }
                for i, value in enumerate(total)
                if np.isfinite(value)
            ]
        if "ph" in frame:
            low, high = PH_RANGE
            rows += [
                {
                    "row": i,
                    "substance": "ph",
                    "value": value,
                    "limit": low if value < low else high,
                    "ratio": np.nan,
                    "kind": "acceptability",
                }
                for i, value in enumerate(frame["ph"])
                if np.isfinite(value) and not low <= value <= high
            ]
        names = ["row", "substance", "value", "limit", "ratio", "kind"]
        table = pd.DataFrame(rows, columns=names)
        # A site may have several samples, so rows are kept apart.
        row = table["row"].astype(int)
        table.insert(0, "site", self.site_[row])
        return table.drop(columns="row").set_index(row)

    def _exceedances(self) -> pd.DataFrame:
        table = self.ratios_
        passed = table["ratio"].gt(1) | table["substance"].eq("ph")
        table = table[passed].copy()
        table["order"] = table["kind"].ne("health")
        table = table.sort_values(
            ["order", "ratio"], ascending=[True, False], kind="stable"
        )
        return table.drop(columns="order")

    def _status(self, passed: pd.DataFrame) -> NDArray[np.object_]:
        status = np.full(len(self.site_), "no limit passed", object)
        status[passed.index] = "poor acceptability"
        health = passed.index[passed["kind"].eq("health")]
        status[health] = "above a health limit"
        return status

    def treatment(self, scale: str = "plant") -> pd.DataFrame:
        """Suggest treatments for each limit that a sample passes.

        Parameters
        ----------
        scale : {"home", "village", "plant"}, default="plant"
            Largest installation to propose. ``"home"`` keeps what a
            family or a small borehole can use.

        Returns
        -------
        DataFrame
            One row for each treatment, the most useful first:
            ``needed``, the part to remove (%); ``removes``, what the
            treatment usually removes (%), or NaN if the sources give
            no figure; ``enough``, ``"yes"``, ``"no"``,
            ``"to test"`` or ``"avoid"``; ``also_treats``, the other
            limits of the sample that it helps with; and a
            ``caution``.

        Notes
        -----
        It is a first choice, not a design. Test the treatment on your
        own water, and ask a specialist before you build it. Whatever
        the treatment, disinfect the water that people drink.

        The usual performances come from the WHO guidelines (2026).

        Examples
        --------
        >>> import pandas as pd
        >>> import watex as wx
        >>> lab = pd.DataFrame({"site": ["F3"], "F": [3.0]})
        >>> plan = wx.WaterQuality().fit(lab).treatment("home")
        >>> plan[["treatment", "needed", "removes", "enough"]]
                   treatment  needed  removes   enough
        0   bone char filter    50.0      NaN  to test
        1  activated alumina    50.0     80.0      yes
        2    reverse osmosis    50.0     80.0      yes
        """
        self._check_fitted()
        check_option(scale, SCALES, "scale")
        return suggest(self._passed, scale)

    def to_frame(self) -> pd.DataFrame:
        """Return the results, one row for each sample."""
        self._check_fitted()
        return pd.DataFrame(
            {n: getattr(self, f"{n}_") for n in self._results}
        )

    @with_docs(SHARED_DOCS)
    def plot(
        self, kind: str = "piper", *, ax: Axes | None = None
    ) -> Axes:
        """Draw the analyses.

        Parameters
        ----------
        kind : {"piper", "limits"}, default="piper"
            ``"piper"`` compares the main ions of the samples.
            ``"limits"`` compares each substance with its limit.
        %(ax)s

        Returns
        -------
        matplotlib Axes
        """
        from ._plot import plot_limits, plot_piper

        self._check_fitted()
        kinds = {"piper": plot_piper, "limits": plot_limits}
        check_option(kind, kinds, "kind")
        return kinds[kind](self, ax)


def _names(sites: NDArray[np.object_]) -> str:
    text = ", ".join(map(str, sites[:5]))
    return text + (", ..." if len(sites) > 5 else "")


def _counts(frame: pd.DataFrame) -> NDArray[np.float64]:
    """Return the E. coli counts. "<1" means that none was found."""
    counts = frame["e_coli"].to_numpy(copy=True)
    for row, limit in frame.attrs["below"].get("e_coli", {}).items():
        counts[row] = 0.0 if limit <= 1 else np.nan
    return counts


def _column(frame: pd.DataFrame, name: str) -> NDArray[np.float64]:
    if name in frame:
        return frame[name].to_numpy(dtype=float)
    return np.full(len(frame), np.nan)


def _sums(
    meq: pd.DataFrame, names: Mapping[str, float]
) -> NDArray[np.float64]:
    """Return the total of the ions given, NaN counting as zero."""
    return meq[[n for n in names if n in meq]].sum(axis=1).to_numpy()


def _balance_error(meq: pd.DataFrame) -> NDArray[np.float64]:
    plus, minus = _sums(meq, CATIONS), _sums(meq, ANIONS)
    with np.errstate(divide="ignore", invalid="ignore"):
        error = 100 * (plus - minus) / (plus + minus)
    for name in _MAJOR:
        error[np.isnan(_column(meq, name))] = np.nan
    return error


def ion_shares(
    meq: pd.DataFrame,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the shares (%) of Ca, Mg, Na + K and HCO3, SO4, Cl.

    Potassium is counted with sodium, carbonate with bicarbonate, and
    nitrate with chloride. NaN if a major ion is missing.
    """
    column = {n: _column(meq, n) for n in EQUIVALENT}
    extra = {n: np.nan_to_num(v) for n, v in column.items()}
    plus = np.column_stack(
        [
            column["calcium"],
            column["magnesium"],
            column["sodium"] + extra["potassium"],
        ]
    )
    minus = np.column_stack(
        [
            column["bicarbonate"] + extra["carbonate"],
            column["sulfate"],
            column["chloride"] + extra["nitrate"],
        ]
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        return (
            100 * plus / plus.sum(axis=1, keepdims=True),
            100 * minus / minus.sum(axis=1, keepdims=True),
        )


def _water_type(meq: pd.DataFrame) -> NDArray[np.object_]:
    labels = []
    for shares, names in zip(
        ion_shares(meq),
        (("Ca", "Mg", "Na"), ("HCO3", "SO4", "Cl")),
        strict=True,
    ):
        best = np.nan_to_num(shares).argmax(axis=1)
        label = np.array(names, dtype=object)[best]
        label[shares.max(axis=1) < 50] = "mixed"
        label[np.isnan(shares).any(axis=1)] = "unknown"
        labels.append(label)
    out = labels[0] + "-" + labels[1]
    out[(labels[0] == "unknown") | (labels[1] == "unknown")] = (
        "unknown"
    )
    return out


def _solids(frame: pd.DataFrame) -> NDArray[np.float64]:
    """Return the measured solids, or the sum of the ions."""
    ions = [n for n in EQUIVALENT if n in frame]
    total = frame[ions].sum(axis=1).to_numpy(copy=True)
    # Half of the bicarbonate is lost when the water is dried.
    total -= 0.508 * np.nan_to_num(_column(frame, "bicarbonate"))
    for name in _MAJOR:
        total[np.isnan(_column(frame, name))] = np.nan
    given = _column(frame, "tds")
    return np.where(np.isnan(given), total, given)
