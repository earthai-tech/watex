"""A fast copy of a slow simulator."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.linalg import cho_factor, solve_triangular
from scipy.stats import chi2, qmc
from sklearn.base import BaseEstimator
from sklearn.exceptions import ConvergenceWarning as FitWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    RBF,
    ConstantKernel,
    WhiteKernel,
)
from sklearn.utils import check_random_state

from ..api.docs import SHARED_DOCS
from ..api.progress import Tracked, current_tracker, tracked
from ..api.registry import Reference, register
from ..api.typing import ArrayLike, NDArray
from ..compat.sklearn import (
    COUNT,
    JOBS,
    SEED,
    validate_params,
)
from ..decorators import with_docs
from ..exceptions import (
    NotFittedError,
    ValidationError,
    WatexWarning,
)

# A range from a value to this many times more is learned as a
# logarithm.
_WIDE = 8.0
# Largest number of shapes that make the results, and the size of the
# smallest one, compared with the largest.
_SHAPES, _SMALL = 20, 1e-3
# Part of the simulations that is kept to measure the error.
_TEST = 0.2
# The copy is good enough when its error is this part of that of the
# data.
_ENOUGH = 0.3
# Simulations used around the answer: at least the first number, and
# the second one for each parameter.
_MOST, _NEAR = 500, 60
# Chains of the search, and their steps in a round.
_CHAINS, _STEPS = 80, 1000
# Answers that are less likely than this are left out.
_RARE = 0.9999
# A misfit above this many errors means that no ground fits.
_POOR = 1.5


@register(
    "learning.surrogate",
    summary="Fast copy of a slow simulator, with its error",
    status="experimental",
    assumptions=(
        "The results change smoothly with the parameters. It works "
        "up to about 8 parameters, inside the limits given."
    ),
    reference=Reference(
        authors=(
            "Higdon, D.",
            "Gattiker, J.",
            "Williams, B.",
            "Rightley, M.",
        ),
        year=2008,
        title=(
            "Computer Model Calibration Using High-Dimensional Output"
        ),
        journal="Journal of the American Statistical Association",
        volume="103",
        pages="570-583",
        doi="10.1198/016214507000000888",
    ),
)
@with_docs(SHARED_DOCS)
class Surrogate(Tracked, BaseEstimator):
    """Learn a slow simulator, then answer in its place.

    A calculation in 3D, or in another program, can take minutes. This
    class runs it a few hundred times, learns how the results depend
    on the parameters, and measures its own error on simulations that
    it did not learn. Then :meth:`predict` takes milliseconds, and
    :meth:`match` finds the parameters that explain a measurement.

    The sections of WATex do not need it: their solver takes less than
    a second.

    Parameters
    ----------
    limits : mapping of str to (float, float)
        Lowest and highest value of each parameter. A positive range
        that is wide is learned as a logarithm.
    n_simulations : int, default=300
        How many times the simulator runs in ``fit``.
    n_jobs : int, optional
        Simulations at the same time. -1 uses all the processors.
    %(random_state)s
    %(verbose)s

    Attributes
    ----------
    error_ : float
        Usual error of the copy on simulations that it did not learn:
        a part of the value if all the results are positive,
        otherwise in the unit of the results.
    simulations_ : DataFrame
        Parameters of all the simulations.
    results_ : ndarray of shape (n_simulations, n_results)
        What the simulator gave.

    Examples
    --------
    >>> import numpy as np
    >>> import watex as wx
    >>> from watex.forward import LayeredEarth
    >>> ab2 = np.geomspace(2, 150, 12)
    >>> def sounding(top, rock, thickness):
    ...     ground = LayeredEarth([top, rock], [thickness])
    ...     return ground.response(ab2)
    >>> fast = wx.Surrogate(
    ...     {"top": (20, 300), "rock": (300, 5000),
    ...      "thickness": (3, 40)},
    ...     n_simulations=100, random_state=0,
    ... ).fit(sounding)
    >>> fast.error_ < 0.02
    True
    """

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "limits": "no_validation",
        "n_simulations": COUNT,
        "n_jobs": JOBS,
        "random_state": SEED,
    }

    def __init__(
        self,
        limits: Mapping[str, tuple[float, float]],
        *,
        n_simulations: int = 300,
        n_jobs: int | None = None,
        random_state: Any = None,
        verbose: int | bool | None = None,
    ) -> None:
        self.limits = limits
        self.n_simulations = n_simulations
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.verbose = verbose

    def fit(self, simulate: Callable[..., ArrayLike]) -> Surrogate:
        """Run the simulator and learn it.

        Parameters
        ----------
        simulate : callable
            Called with one keyword for each parameter, such as
            ``simulate(top=100, thickness=12)``. It returns an array
            that always has the same size.

        Returns
        -------
        Surrogate
            The fitted object.
        """
        self._prepare()
        random = check_random_state(self.random_state)
        self._simulate = simulate
        # A Sobol sequence fills the space without holes.
        sobol = qmc.Sobol(
            len(self._names), seed=random.randint(2**31 - 1)
        )
        with warnings.catch_warnings():
            # Any number of points is fine here.
            warnings.simplefilter("ignore", UserWarning)
            place = sobol.random(self.n_simulations)
        results = self._run(place)
        self._log = bool((results > 0).all())
        known = np.log(results) if self._log else results

        # The last points of the sequence are spread everywhere too.
        kept = max(5, round(_TEST * len(place)))
        with current_tracker().stage("learning", 2) as progress:
            copy = _Copy(place[:-kept], known[:-kept])
            left = copy.predict(place[-kept:]) - known[-kept:]
            self.error_ = float(np.sqrt(np.mean(left**2)))
            progress.step(error=self.error_)
            self._copy = _Copy(place, known, like=copy)
            progress.step()
        self._place, self._known = place, known
        self.simulations_ = self._table(place)
        self.results_ = results
        return self

    def predict(self, values: Any) -> NDArray[np.float64]:
        """Return the results without the simulator.

        Parameters
        ----------
        values : mapping or DataFrame
            A value, or one for each case, for each parameter.

        Returns
        -------
        ndarray of shape (n_results,) or (n_cases, n_results)
        """
        self._check_fitted()
        single = isinstance(values, Mapping) and all(
            np.ndim(v) == 0 for v in values.values()
        )
        table = pd.DataFrame(values, index=[0] if single else None)
        missing = [n for n in self._names if n not in table]
        if missing:
            raise ValidationError(
                f"Missing parameters: {', '.join(missing)}."
            )
        numbers = table[self._names].to_numpy(dtype=float)
        low, high = np.array([self.limits[n] for n in self._names]).T
        outside = (numbers < low) | (numbers > high)
        if outside.any():
            names = np.array(self._names)[outside.any(axis=0)]
            warnings.warn(
                f"Some values of {', '.join(names)} are outside of "
                "the limits that were learned. The results there can "
                "be very wrong.",
                WatexWarning,
                stacklevel=2,
            )
        found = self._copy.predict(self._to_unit(numbers))
        found = np.exp(found) if self._log else found
        return found[0] if single else found

    @tracked
    @validate_params(
        {
            "max_rounds": COUNT,
            "n_new": COUNT,
        }
    )
    def match(
        self,
        observed: ArrayLike,
        *,
        error: ArrayLike = 0.05,
        max_rounds: int = 5,
        n_new: int = 60,
    ) -> pd.DataFrame:
        """Find the parameters that explain a measurement.

        It searches with the fast copy, runs the simulator around the
        answer, learns these new results and searches again, until the
        copy is much better than the data.

        Parameters
        ----------
        observed : array-like
            The measurements, as the simulator gives them.
        error : float or array-like, default=0.05
            Usual error of the measurements: a part of their value if
            all the results are positive, otherwise in their unit.
        max_rounds : int, default=5
            Largest number of times that the simulator runs again.
        n_new : int, default=60
            Simulations in each round.

        Returns
        -------
        DataFrame
            One row for each parameter: ``low``, ``median`` and
            ``high``, the interval that holds the true value 9 times
            out of 10. ``frame.attrs`` has ``misfit``, in errors of
            the data, 1 for a good match; ``copy_error``, that of the
            copy around the answer, in the same unit; and
            ``samples``, the values that explain the data.
        """
        self._check_fitted()
        data = np.asarray(observed, dtype=float)
        if data.shape != self._known.shape[1:]:
            raise ValidationError(
                f"`observed` needs {self._known.shape[1]} values, as "
                f"the simulator gives. Got shape {data.shape}."
            )
        if self._log:
            if not (data > 0).all():
                raise ValidationError("`observed` must be positive.")
            data = np.log(data)
        size = np.broadcast_to(
            np.asarray(error, dtype=float), data.shape
        )
        if not (size > 0).all():
            raise ValidationError("`error` must be more than 0.")

        random = check_random_state(self.random_state)
        # In errors of the data, the noise of each value is 1.
        place, known = self._place, (self._known - data) / size
        kept = max(_MOST, _NEAR * len(self._names))
        doubt = self.error_ / size
        cover = np.diag(1 + doubt**2)
        copy, gap = None, np.inf
        # Always begin wide, or the intervals come out too narrow.
        first = np.argsort(np.mean(known**2, axis=1))[:_CHAINS]
        start = place[first]
        for count in range(max_rounds + 1):
            far = np.mean(known**2, axis=1)
            order = np.argsort(far)
            # Far simulations stay too: another answer can hide there.
            near = order[:kept]
            copy = _Copy(place[near], known[near], like=copy)
            # While no simulation is close, accept a wide range.
            heat = max(1.0, float(far[order[len(place) // 20]]) / 3)
            last = count == max_rounds
            samples = _search(copy, cover * heat, start, random)
            if last or (gap < _ENOUGH and heat == 1):
                break
            new = samples[random.randint(len(samples), size=n_new)]
            real = self._run(new)
            real = (
                (np.log(real) if self._log else real) - data
            ) / size
            left = copy.predict(new) - real
            gap = float(np.sqrt(np.mean(left**2)))
            # The errors of the copy go together, so keep their links.
            cover = np.eye(len(data)) + left.T @ left / len(left)
            current_tracker().info(
                f"round {count + 1}: best misfit "
                f"{np.sqrt(far.min()):.3g}, error of the copy "
                f"{gap:.3g}"
            )
            place = np.concatenate([place, new])
            known = np.concatenate([known, real])

        misfit = float(np.sqrt(np.mean(known**2, axis=1).min()))
        if misfit > _POOR:
            warnings.warn(
                f"The best simulation is {misfit:.1f} errors away "
                "from the data. Give wider limits, more rounds, or a "
                "larger error. The intervals can not be trusted.",
                WatexWarning,
                stacklevel=3,
            )
        table = self._table(samples)
        out = table.quantile([0.05, 0.5, 0.95]).T
        out.columns = ["low", "median", "high"]
        out.attrs = {
            "misfit": misfit,
            "copy_error": gap,
            "samples": table,
        }
        return out

    def _prepare(self) -> None:
        if not isinstance(self.limits, Mapping) or not self.limits:
            raise ValidationError(
                "`limits` needs the lowest and highest value of each "
                "parameter, such as {'thickness': (3, 40)}."
            )
        for name, ends in self.limits.items():
            if np.shape(ends) != (2,) or not ends[0] < ends[1]:
                raise ValidationError(
                    f"The limits of {name!r} must be a lower and a "
                    f"higher value, got {ends!r}."
                )
        least = 10 * len(self.limits)
        if self.n_simulations < least:
            raise ValidationError(
                f"{len(self.limits)} parameters need at least {least} "
                f"simulations, got {self.n_simulations}."
            )
        self._names = list(self.limits)
        low, high = np.array(list(self.limits.values()), float).T
        with np.errstate(divide="ignore", invalid="ignore"):
            self._wide = (low > 0) & (high / low >= _WIDE)

    def _ends(self) -> tuple[NDArray, NDArray]:
        ends = np.array(list(self.limits.values()), float)
        ends[self._wide] = np.log(ends[self._wide])
        return ends[:, 0], ends[:, 1]

    def _to_unit(self, numbers: NDArray) -> NDArray:
        low, high = self._ends()
        numbers = numbers.copy()
        numbers[:, self._wide] = np.log(numbers[:, self._wide])
        return (numbers - low) / (high - low)

    def _table(self, place: NDArray) -> pd.DataFrame:
        low, high = self._ends()
        numbers = low + place * (high - low)
        numbers[:, self._wide] = np.exp(numbers[:, self._wide])
        return pd.DataFrame(numbers, columns=self._names)

    def _run(self, place: NDArray) -> NDArray:
        cases = self._table(place).to_dict("records")
        # One result at a time, so that the bar moves.
        found = Parallel(n_jobs=self.n_jobs, return_as="generator")(
            delayed(self._simulate)(**case) for case in cases
        )
        found = [
            np.asarray(f, dtype=float).ravel()
            for f in current_tracker().loop(
                found, "simulations", len(cases)
            )
        ]
        if len({len(f) for f in found}) > 1:
            raise ValidationError(
                "The simulator must always return the same number of "
                "values."
            )
        out = np.array(found)
        bad = ~np.isfinite(out).all(axis=1)
        if bad.any():
            raise ValidationError(
                f"The simulator gave missing or infinite values for "
                f"{cases[int(bad.argmax())]}."
            )
        return out

    def _check_fitted(self) -> None:
        if not hasattr(self, "error_"):
            raise NotFittedError(
                "This Surrogate has not learned a simulator yet. Call "
                "`fit` first."
            )


class _Copy:
    """Gaussian processes for the main shapes of the results."""

    def __init__(
        self, place: NDArray, known: NDArray, like: _Copy | None = None
    ) -> None:
        self._mean = known.mean(axis=0)
        _, size, shapes = np.linalg.svd(
            known - self._mean, full_matrices=False
        )
        count = max(1, int((size > _SMALL * size[0]).sum()))
        self._shapes = shapes[: min(count, _SHAPES)]
        part = (known - self._mean) @ self._shapes.T
        self._scale = max(float(part[:, 0].std()), 1e-12)
        self._middle = place.mean(axis=0)
        self._wide = place.std(axis=0) + 1e-9
        kernel = ConstantKernel(1.0, (1e-3, 1e4)) * RBF(
            np.full(place.shape[1], 2.0), (0.05, 1e3)
        ) + WhiteKernel(1e-5, (1e-10, 1e-1))
        if like is not None:
            # Begin with what was learned before: it is close.
            kernel = like._model.kernel_
        self._model = GaussianProcessRegressor(kernel)
        with warnings.catch_warnings():
            # A parameter without effect has no best distance.
            warnings.simplefilter("ignore", FitWarning)
            self._model.fit(self._unit(place), part / self._scale)

    def _unit(self, place: NDArray) -> NDArray:
        return (place - self._middle) / self._wide

    def predict(self, place: NDArray) -> NDArray:
        part = self._model.predict(self._unit(place))
        part = np.reshape(part, (len(place), -1))
        return self._mean + self._scale * part @ self._shapes


def _search(
    copy: _Copy,
    cover: NDArray,
    start: NDArray,
    random: np.random.RandomState,
) -> NDArray:
    """Return places that explain the data, by differential evolution.

    ``cover`` is the covariance of the data and of the copy together.
    """
    lower = cho_factor(cover, lower=True)[0]

    def score(place: NDArray) -> NDArray:
        inside = ((place >= 0) & (place <= 1)).all(axis=1)
        out = np.full(len(place), -np.inf)
        if inside.any():
            left = copy.predict(place[inside]).T
            left = solve_triangular(lower, left, lower=True)
            out[inside] = -0.5 * (left**2).sum(axis=0)
        return out

    count, size = _CHAINS, start.shape[1]
    walkers = start[np.arange(count) % len(start)]
    walkers = walkers + 0.01 * random.normal(size=walkers.shape)
    walkers = np.clip(walkers, 1e-3, 1 - 1e-3)
    best = score(walkers)
    kept, scores = [], []
    halves = np.arange(count) < count // 2
    for step in range(_STEPS):
        for moving in (halves, ~halves):
            others = walkers[~moving]
            one, two = random.randint(
                len(others), size=(2, moving.sum())
            )
            # Now and then a full jump, from one answer to another.
            far = 1.0 if step % 10 == 0 else 2.38 / np.sqrt(2 * size)
            small = random.choice([0.3, 1.0], size=(moving.sum(), 1))
            tried = walkers[moving] + far * small * (
                others[one] - others[two]
            )
            tried += 1e-4 * random.normal(size=tried.shape)
            found = score(tried)
            luck = np.log(random.uniform(size=len(tried)))
            better = luck < found - best[moving]
            where = np.flatnonzero(moving)[better]
            walkers[where], best[where] = tried[better], found[better]
        if step >= _STEPS // 2 and step % 5 == 0:
            kept.append(walkers.copy())
            scores.append(best.copy())
    kept, scores = np.concatenate(kept), np.concatenate(scores)
    # A chain can stay on a place that explains the data much worse.
    return kept[scores > scores.max() - chi2.ppf(_RARE, size) / 2]
