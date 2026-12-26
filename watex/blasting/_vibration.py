"""Speed of the ground after a blast, and the charge it allows."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import numpy as np
import pandas as pd
from scipy import stats

from ..api.docs import SHARED_DOCS
from ..api.registry import register
from ..api.typing import ArrayLike, NDArray
from ..base import BaseSurveyModel
from ..compat.sklearn import FRACTION, POSITIVE
from ..decorators import with_docs
from ..exceptions import SurveyError, ValidationError
from ..utils.validation import find_columns
from ._rules import BlastRules, blast_rules

if TYPE_CHECKING:
    from matplotlib.axes import Axes

# Before a blast is recorded: the doubt on the level of the law, on its
# exponent and on each blast, in natural logarithms, and how many
# blasts this knowledge is worth. See docs/scripts/check_blast_law.py.
_LEVEL, _SLOPE, _SCATTER, _WORTH = 0.5, 0.15, 0.35, 8
# The level is known best near this scaled distance (m/kg^0.5).
_MIDDLE = np.log(20.0)
_ENOUGH = 20
_GRID = np.linspace(np.log(0.5), np.log(5000), 4001)


class _Law(NamedTuple):
    """The logarithm of the speed, as a line with its doubt."""

    line: NDArray
    spread: NDArray
    variance: float
    freedom: float

    def middle(self, scaled: NDArray) -> NDArray:
        return self.line[0] + self.line[1] * (scaled - _MIDDLE)

    def error(self, scaled: NDArray, place: Any = 0.0) -> NDArray:
        """Return the doubt on the next blast.

        ``place`` is the error of the distance, as a part of it.
        """
        away = scaled - _MIDDLE
        (a, b), (_, c) = self.spread
        doubt = a + 2 * b * away + c * away**2
        moved = (self.line[1] * place) ** 2
        return np.sqrt(self.variance * (1 + doubt) + moved)


def _learn(
    constant: float, exponent: float, x: NDArray, y: NDArray
) -> _Law:
    """Correct the usual law with the recorded blasts."""
    usual = np.array(
        [np.log(constant) - exponent * _MIDDLE, -exponent]
    )
    weight = np.diag([_SCATTER / _LEVEL, _SCATTER / _SLOPE]) ** 2
    rows = np.column_stack([np.ones(len(x)), x - _MIDDLE])
    total = weight + rows.T @ rows
    line = np.linalg.solve(total, weight @ usual + rows.T @ y)
    left = y - rows @ line
    moved = line - usual
    squares = (
        _WORTH * _SCATTER**2 + left @ left + moved @ weight @ moved
    )
    freedom = _WORTH + len(x)
    return _Law(line, np.linalg.inv(total), squares / freedom, freedom)


@register(
    "blasting.vibration",
    summary="Speed of the ground after a blast, and its charge",
    status="experimental",
    assumptions=(
        "The speed depends on the distance and on the charge that "
        "explodes at the same time, by a power law, and the next "
        "blast is made as the recorded ones."
    ),
)
@with_docs(SHARED_DOCS)
class BlastVibration(BaseSurveyModel):
    """Find the charge that keeps the next houses safe.

    WATex begins with the usual law of the vibrations and a wide
    doubt. Each recorded blast corrects the law and makes the doubt
    smaller. The charge comes from the doubt, not from the middle of
    the law, which half of the blasts pass.

    Parameters
    ----------
    rules : str, BlastRules or dict, default="france"
        The limits: a country of :func:`~watex.blast_rules`, your own
        :class:`~watex.BlastRules`, or their values.
    chance : float, default=0.05
        Part of the blasts that can pass the limit.
    constant : float, default=1140.0
        Speed of the usual law at a scaled distance of 1 (mm/s).
    exponent : float, default=1.6
        How fast the usual speed becomes smaller with the distance.
    %(verbose)s

    Attributes
    ----------
    constant_, exponent_ : float
        The law of this site, corrected by the recorded blasts.
    scatter_ : float
        A blast is often this many times over or under the law.
    blasts_ : DataFrame or None
        The recorded blasts, with ``scaled_distance`` (m/kg^0.5) and
        ``expected``: the speed of the law (mm/s).
    rules_ : BlastRules
        The limits.
    fit_log_ : list of str
        What WATex decided, and what to check.

    See Also
    --------
    blast_rules : The rules of a country.
    BlastZones : Zones to empty, with the rocks that fly.
    QuarryEstimate : Volume of a rock quarry, as a range.

    Notes
    -----
    This tool advises. The person who signs the blast decides. It
    says nothing of the flyrock, which can kill much farther than the
    distance where the ground still moves too much.

    The default law is the one of the Australian standard AS 2187.2
    for average conditions. A blast without a free face, such as a
    trench or a first cut, can be much stronger: use a higher
    ``constant``, and record it.

    Examples
    --------
    >>> import pandas as pd
    >>> import watex as wx
    >>> law = wx.BlastVibration().fit()
    >>> charge = law.max_charge([200, 400])["charge"]
    >>> charge.round().tolist()
    [25.0, 102.0]

    With recorded blasts:

    >>> blasts = pd.DataFrame(
    ...     {
    ...         "distance": [150, 220, 300, 410, 520],
    ...         "charge": [40, 60, 45, 80, 60],
    ...         "speed": [6.9, 5.1, 2.4, 2.5, 1.3],
    ...     }
    ... )
    >>> law = wx.BlastVibration().fit(blasts)
    >>> bool(law.max_charge(400)["charge"][0] > 102)
    True
    """

    _kind = "Blast vibration"
    _results = {"constant": "mm/s", "exponent": "", "scatter": ""}
    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "rules": "no_validation",
        "chance": FRACTION,
        "constant": POSITIVE,
        "exponent": POSITIVE,
    }

    def __init__(
        self,
        rules: str | BlastRules | Mapping[str, Any] = "france",
        *,
        chance: float = 0.05,
        constant: float = 1140.0,
        exponent: float = 1.6,
        verbose: int | bool | None = None,
    ) -> None:
        self.rules = rules
        self.chance = chance
        self.constant = constant
        self.exponent = exponent
        self.verbose = verbose

    def fit(
        self, blasts: pd.DataFrame | None = None
    ) -> BlastVibration:
        """Learn the law of the site.

        Parameters
        ----------
        blasts : DataFrame, optional
            One row for each record: ``distance`` (m), ``charge`` that
            explodes at the same time (kg) and ``speed`` of the ground
            (mm/s). The ``frequency`` (Hz) is optional.

        Returns
        -------
        BlastVibration
            The fitted object.
        """
        self.rules_ = _read_rules(self.rules)
        log: list[str] = []
        table = None if blasts is None else _read_blasts(blasts, log)
        x = y = np.empty(0)
        if table is not None:
            x = np.log(table["scaled_distance"].to_numpy())
            y = np.log(table["speed"].to_numpy())
        self._law = _learn(self.constant, self.exponent, x, y)
        (level, slope), self._seen = self._law.line, None
        self.exponent_ = float(-slope)
        self.constant_ = float(np.exp(level - slope * _MIDDLE))
        self.scatter_ = float(np.exp(np.sqrt(self._law.variance)))
        if table is None:
            log.append(
                "No blast is recorded here, so the charge comes from "
                "the usual law and a wide doubt. Record the first "
                "blasts with a seismograph, then fit again."
            )
        else:
            table["expected"] = np.exp(self._law.middle(x))
            self._seen = float(x.min()), float(x.max())
            if len(x) < _ENOUGH:
                log.append(
                    f"{len(x)} records only. Thirty are usual for a "
                    "law that can be trusted."
                )
            if slope > -0.8:
                log.append(
                    f"The speed falls slowly with the distance "
                    f"(exponent {-slope:.2g}). Record at more "
                    "distances, and check the charges."
                )
            self._look_at_frequency(table, log)
        self.blasts_ = table
        return self._finish(log)

    def _look_at_frequency(
        self, table: pd.DataFrame, log: list[str]
    ) -> None:
        if "frequency" not in table or not self.rules_.weights:
            return
        limit = self.rules_.limit(table["frequency"].dropna())
        slow = np.mean(limit < self.rules_.speed) if len(limit) else 0
        if slow > 0:
            log.append(
                f"{slow:.0%} of the records have a low frequency, "
                "where the limit is smaller. Give this `frequency` "
                "to max_charge."
            )

    def predict(
        self,
        distance: ArrayLike,
        charge: ArrayLike,
        *,
        frequency: ArrayLike | None = None,
        distance_error: ArrayLike = 0.0,
    ) -> pd.DataFrame:
        """Predict the speed of the ground after a blast.

        Parameters
        ----------
        distance : array-like
            Distance to the house (m).
        charge : array-like
            Charge that explodes at the same time (kg).
        frequency : array-like, optional
            Main frequency of the ground (Hz), for the limit.
        distance_error : array-like, default=0.0
            Usual error of the distance (m), from the GPS and the
            image.

        Returns
        -------
        DataFrame
            ``speed_low``, ``speed`` and ``speed_high`` (mm/s), a 90
            percent interval, the ``limit`` and the ``chance`` to pass
            it. ``outside`` says that no blast was recorded at such a
            distance for such a charge.
        """
        self._check_fitted()
        found = _columns(
            distance=distance,
            charge=charge,
            distance_error=distance_error,
        )
        if (found["charge"] <= 0).any():
            raise ValidationError("`charge` must be over 0 kg.")
        x = np.log(found["distance"] / np.sqrt(found["charge"]))
        x = x.to_numpy()
        law = self._law
        middle = law.middle(x)
        error = law.error(
            x, found["distance_error"] / found["distance"]
        )
        wide = stats.t.ppf(0.95, law.freedom) * error
        limit = np.broadcast_to(
            self.rules_.limit(frequency), len(found)
        )
        return pd.DataFrame(
            {
                "distance": found["distance"],
                "charge": found["charge"],
                "speed_low": np.exp(middle - wide),
                "speed": np.exp(middle),
                "speed_high": np.exp(middle + wide),
                "limit": limit,
                "chance": stats.t.sf(
                    (np.log(limit) - middle) / error, law.freedom
                ),
                "outside": self._is_outside(x),
            }
        )

    def _is_outside(self, x: NDArray) -> NDArray:
        if self._seen is None:
            return np.ones(len(x), bool)
        low, high = self._seen
        return (x < low - 0.1) | (x > high + 0.1)

    def max_charge(
        self,
        distance: ArrayLike,
        *,
        frequency: ArrayLike | None = None,
        distance_error: ArrayLike = 0.0,
    ) -> pd.DataFrame:
        """Return the charge that each distance allows.

        Parameters
        ----------
        distance : array-like
            Distance to the nearest house (m).
        frequency : array-like, optional
            Main frequency of the ground (Hz), for the limit.
        distance_error : array-like, default=0.0
            Usual error of the distance (m), from the GPS and the
            image.

        Returns
        -------
        DataFrame
            ``charge``: the highest one to explode at the same time
            (kg), for the ``chance`` of the object. It is 0 where the
            rules forbid a blast, and ``allowed`` is then False.
            ``charge_middle`` is the one of the middle of the law:
            half of such blasts pass the limit. ``limit`` is in mm/s.
        """
        self._check_fitted()
        found = _columns(
            distance=distance, distance_error=distance_error
        )
        r = found["distance"].to_numpy()
        part = found["distance_error"].to_numpy() / r
        limit = np.broadcast_to(self.rules_.limit(frequency), len(r))
        law, goal = self._law, np.log(limit)
        times = stats.t.isf(self.chance, law.freedom)
        middle = law.middle(_GRID)
        careful = np.array(
            [
                _first(middle + times * law.error(_GRID, p) - g)
                for p, g in zip(part, goal, strict=True)
            ]
        )
        half = np.array([_first(middle - g) for g in goal])
        allowed = r >= self.rules_.house_distance
        charge = (r / np.exp(careful)) ** 2
        return pd.DataFrame(
            {
                "distance": r,
                "limit": limit,
                "allowed": allowed,
                "charge": np.where(allowed, charge, 0.0),
                "charge_middle": (r / np.exp(half)) ** 2,
                "outside": self._is_outside(careful),
            }
        )

    def plot(self, kind: str = "law", ax: Axes | None = None) -> Axes:
        """Draw the law, or the charge against the distance.

        Parameters
        ----------
        kind : {"law", "charge"}, default="law"
            ``"law"``: the speed against the scaled distance, with the
            recorded blasts. ``"charge"``: the charge that each
            distance allows.
        ax : matplotlib Axes, optional
            Where to draw.

        Returns
        -------
        matplotlib Axes
            The figure.
        """
        from ._draw import draw_charge, draw_law

        self._check_fitted()
        draw = {"law": draw_law, "charge": draw_charge}
        if kind not in draw:
            raise ValidationError(
                f"`kind` must be 'law' or 'charge'. Got {kind!r}."
            )
        return draw[kind](self, ax)


def _first(over: NDArray) -> float:
    """Return where a curve on the grid comes under 0."""
    under = np.flatnonzero(over < 0)
    if not len(under):
        return np.inf
    i = under[0]
    if i == 0:
        return float(_GRID[0])
    share = over[i - 1] / (over[i - 1] - over[i])
    return float(_GRID[i - 1] + share * (_GRID[i] - _GRID[i - 1]))


def _read_rules(rules: Any) -> BlastRules:
    if isinstance(rules, BlastRules):
        return rules
    if isinstance(rules, str):
        return blast_rules(rules)
    if isinstance(rules, Mapping):
        return BlastRules().change(**rules)
    raise ValidationError(
        "`rules` must be the name of a country, a BlastRules or a "
        f"dict. Got {type(rules).__name__}."
    )


def _columns(**values: Any) -> pd.DataFrame:
    """Join numbers and lists into one table, and check them."""
    arrays = [
        np.atleast_1d(np.asarray(v, float)) for v in values.values()
    ]
    try:
        arrays = np.broadcast_arrays(*arrays)
    except ValueError:
        raise ValidationError(
            f"{', '.join(values)} must have the same length."
        ) from None
    out = pd.DataFrame(dict(zip(values, arrays, strict=True)))
    if not np.isfinite(out.to_numpy()).all():
        raise ValidationError("A distance or a charge is missing.")
    if (out["distance"] <= 0).any():
        raise ValidationError("`distance` must be over 0 m.")
    if (out["distance_error"] < 0).any():
        raise ValidationError("`distance_error` must be 0 or more.")
    return out


def _read_blasts(blasts: pd.DataFrame, log: list[str]) -> pd.DataFrame:
    if not isinstance(blasts, pd.DataFrame):
        raise ValidationError(
            f"`blasts` must be a table. Got {type(blasts).__name__}."
        )
    found, notes = find_columns(
        blasts, ["distance", "charge", "speed"], ["frequency"]
    )
    log.extend(notes)
    table = pd.DataFrame(
        {n: pd.to_numeric(blasts[c]) for n, c in found.items()}
    ).reset_index(drop=True)
    main = table[["distance", "charge", "speed"]]
    good = (main > 0).all(axis=1)
    if not good.any():
        raise SurveyError(
            "No blast has a distance, a charge and a speed over 0."
        )
    if not good.all():
        log.append(
            f"{(~good).sum()} records without a distance, a charge or "
            "a speed over 0 were left out."
        )
    table = table[good].reset_index(drop=True)
    table["scaled_distance"] = table["distance"] / np.sqrt(
        table["charge"]
    )
    return table
