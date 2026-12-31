from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.registry import register
from ..api.typing import NDArray, SurveyLike
from ..base import BaseSurveyModel
from ..compat.sklearn import POSITIVE
from ..decorators import with_docs
from ..io import read_jar_tests
from ..io._plant import RAW

if TYPE_CHECKING:
    from matplotlib.axes import Axes

# The water is cloudy again when it passes the clearest jar by this
# factor, and by this much (NTU). Less is the error of a jar test.
_AGAIN, _MORE = 1.5, 1.0


@register(
    "treatment.jar_test",
    summary="Smallest dose of coagulant that reaches a goal",
    status="experimental",
    assumptions=(
        "The jars were stirred and left to settle like the plant. "
        "Between two jars, the logarithm of the turbidity follows a "
        "straight line."
    ),
)
@with_docs(SHARED_DOCS)
class JarTest(BaseSurveyModel):
    """Find the best dose of coagulant in jar tests.

    A jar test puts the same water in some jars, with a different
    dose in each one. The best dose is the smallest that makes the
    water clear enough. WATex reads one test or hundreds of them, and
    says which ones do not answer the question.

    Parameters
    ----------
    goal : float, default=5.0
        Highest turbidity accepted in the settled water (NTU), before
        the filters. Take the one of your plant.
    %(verbose)s

    Attributes
    ----------
    test_ : ndarray of str
        Name of each test.
    dose_ : ndarray
        Best dose of each test (mg/L). NaN if the goal was not
        reached.
    low_, high_ : ndarray
        Last dose tried that was not enough, and first one that was.
        The true best dose is usually between them.
    clearest_ : ndarray
        Dose of the clearest jar (mg/L).
    settled_ : ndarray
        Turbidity in the clearest jar (NTU).
    too_much_ : ndarray
        First dose at which the water was cloudy again (mg/L), or
        NaN.
    status_ : ndarray of str
        ``"found"``, ``"try less"`` when the smallest dose was
        already enough, ``"try more"`` when the clearest jar had the
        largest dose and it was not enough, or ``"not reached"`` when
        more product did not help.
    data_ : DataFrame
        The jars, as WATex read them.
    fit_log_ : list of str
        What WATex decided, and what to check.

    See Also
    --------
    watex.io.read_jar_tests : How the file is read.
    simulate_plant : Invented jar tests, to try it.

    Notes
    -----
    The dose is taken between two jars, on a straight line for the
    logarithm of the turbidity. It cannot be more precise than the
    distance between the jars: look at ``low_`` and ``high_``.

    With ``"try less"``, the best dose is at most the smallest one
    tried. It is given in ``dose_``, and ``low_`` is 0.

    Settled water is not yet drinking water. It must be filtered and
    disinfected.

    Examples
    --------
    >>> import pandas as pd
    >>> import watex as wx
    >>> jars = pd.DataFrame(
    ...     {
    ...         "dose": [10, 20, 30, 40, 50, 60],
    ...         "settled turbidity": [38, 14, 6.0, 3.0, 2.4, 5.5],
    ...     }
    ... )
    >>> test = wx.JarTest(goal=5).fit(jars)
    >>> test.dose_.round(1), test.status_
    (array([32.6]), array(['found'], dtype=object))
    >>> test.too_much_
    array([60.])
    """

    _kind = "Jar tests"
    _reader = staticmethod(read_jar_tests)
    _results = {
        "test": "",
        "status": "",
        "dose": "mg/L",
        "low": "mg/L",
        "high": "mg/L",
        "clearest": "mg/L",
        "settled": "NTU",
        "too_much": "mg/L",
    }
    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "goal": POSITIVE,
    }

    def __init__(
        self,
        goal: float = 5.0,
        *,
        verbose: int | bool | None = None,
    ) -> None:
        self.goal = goal
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        data: SurveyLike,
        *,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> JarTest:
        """Find the best dose of each test.

        Parameters
        ----------
        %(data_survey)s
            One row for each jar: ``dose`` (mg/L) and
            ``settled_turbidity`` (NTU), and if you have them
            ``test``, ``date``, ``final_ph`` and the raw water.
        %(columns)s
        %(sheet)s

        Returns
        -------
        JarTest
            The fitted object.
        """
        jars = read_jar_tests(data, columns=columns, sheet=sheet)
        log = list(jars.attrs["log"])
        rows = [
            {"test": name, **self._solve(part, str(name), log)}
            for name, part in jars.groupby("test", sort=False)
        ]
        table = pd.DataFrame(rows)
        for name in self._results:
            kind = object if name in ("test", "status") else float
            setattr(self, f"{name}_", table[name].to_numpy(kind))
        self.data_ = jars
        self._tell(log)
        return self._finish(log)

    def to_frame(self) -> pd.DataFrame:
        """Return one row for each test, with its raw water.

        The table is ready to learn the dose from the raw water.

        Returns
        -------
        DataFrame
            ``test``, ``date``, the raw water, then the results.
        """
        self._check_fitted()
        found = pd.DataFrame(
            {n: getattr(self, f"{n}_") for n in self._results}
        )
        water = [n for n in ("date", *RAW) if n in self.data_]
        first = self.data_.groupby("test", sort=False)[water].first()
        first = first.reindex(self.test_).reset_index(drop=True)
        return pd.concat(
            [found[["test"]], first, found.drop(columns="test")],
            axis=1,
        )

    @with_docs(SHARED_DOCS)
    def plot(
        self, test: str | None = None, *, ax: Axes | None = None
    ) -> Axes:
        """Draw the settled turbidity against the dose.

        Parameters
        ----------
        test : str, optional
            Test to draw. By default, the only one, or the doses of
            all the tests against the raw turbidity.
        %(ax)s

        Returns
        -------
        matplotlib Axes
        """
        from ._plot import plot_doses, plot_test

        self._check_fitted()
        if test is None and len(self.test_) > 1:
            return plot_doses(self, ax)
        return plot_test(self, test, ax)

    def _solve(
        self, part: pd.DataFrame, name: str, log: list[str]
    ) -> dict[str, Any]:
        """Return the results of one test."""
        # Jars with the same dose are one jar measured several times.
        logs = np.log(part["settled_turbidity"].clip(lower=0.01))
        mean = np.exp(logs.groupby(part["dose"]).mean())
        dose, water = mean.index.to_numpy(float), mean.to_numpy(float)
        best = int(water.argmin())
        out: dict[str, Any] = {
            "clearest": dose[best],
            "settled": water[best],
            "too_much": np.nan,
            "low": np.nan,
            "high": np.nan,
            "dose": np.nan,
        }
        after = np.flatnonzero(
            (water > _AGAIN * water[best])
            & (water > water[best] + _MORE)
            & (np.arange(len(water)) > best)
        )
        if len(after):
            out["too_much"] = dose[after[0]]
        enough = np.flatnonzero(water <= self.goal)
        if not len(enough):
            last = best == len(dose) - 1
            out["status"] = "try more" if last else "not reached"
            out["low"] = dose[-1] if last else np.nan
            return out
        first = int(enough[0])
        out["high"] = dose[first]
        if first == 0:
            # Nothing says how much less would be enough.
            return out | {
                "status": "try less",
                "low": 0.0,
                "dose": dose[0],
            }
        out["low"] = dose[first - 1]
        if (water[first : best + 1] > _AGAIN * self.goal).any():
            log.append(
                f"In test {name}, a jar with more product was much "
                "less clear, and the next one was clear again. Do "
                "this test again."
            )
        out["dose"] = _between(
            dose[first - 1 : first + 1],
            water[first - 1 : first + 1],
            self.goal,
        )
        return out | {"status": "found"}

    def _tell(self, log: list[str]) -> None:
        advice = {
            "try less": (
                "already reached the goal with the smallest dose. "
                "Start the next ones lower"
            ),
            "try more": (
                "did not reach the goal, and the largest dose was the "
                "best. Go higher"
            ),
            "not reached": (
                "did not reach the goal, and more product did not "
                "help. Look at the pH, the alkalinity or another "
                "product"
            ),
        }
        for status, text in advice.items():
            names = self.test_[self.status_ == status]
            if len(names):
                log.append(f"{_names(names)} {text}.")
        again = self.test_[np.isfinite(self.too_much_)]
        if len(again):
            log.append(
                f"{_names(again)}: with too much product, the water "
                "was cloudy again."
            )


def _between(dose: NDArray, water: NDArray, goal: float) -> float:
    """Return where the turbidity passes the goal, between two jars."""
    level = np.log(water)
    share = (level[0] - np.log(goal)) / (level[0] - level[1])
    return float(dose[0] + share * (dose[1] - dose[0]))


def _names(names: NDArray) -> str:
    if len(names) > 5:
        return f"{len(names)} tests ({', '.join(names[:3])}, ...)"
    return f"Test{'s' if len(names) > 1 else ''} {', '.join(names)}"
