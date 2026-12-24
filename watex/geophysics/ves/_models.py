"""Other models of a sounding: how many layers, equivalent, smooth."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pandas as pd

from ...api.typing import NDArray
from ...exceptions import ValidationError
from ...forward import LayeredEarth
from ...inversion import Inversion

# Rounds of the robust inversion, and residual (in errors) from which
# a measurement loses weight. 2.5 keeps 99 percent of normal ones.
_ROUNDS, _SUSPECT = 8, 2.5
# A measurement below this weight is reported.
REJECTED = 0.5
# Standard deviation of a parameter that the user fixed (logarithm).
FIXED = 1e-3
# A misfit this near the best one (percent) is not worse in practice.
_CLOSE = 0.5
_DRAWS = 600
# What a measurement without weight costs in the score.
_LEFT_OUT = _SUSPECT**2


def choose_count(
    fit: Callable[[int], tuple[Inversion, NDArray]],
    error: float,
    largest: int,
) -> tuple[int, tuple[Inversion, NDArray], pd.DataFrame]:
    """Return the number of layers that explains enough, and no more.

    Layers are added one at a time, until one more does not help, or
    two more while the misfit is above the error. The score is
    the Bayesian information criterion: the lowest wins.
    """
    found: dict[int, tuple[Inversion, NDArray]] = {}
    table = pd.DataFrame()
    for n in range(1, largest + 1):
        found[n] = fit(n)
        sums = pd.Series(
            {
                k: float(np.sum(weights * solution.residual**2))
                for k, (solution, weights) in found.items()
            }
        )
        size = len(found[n][1])
        total = pd.Series({k: w.sum() for k, (_, w) in found.items()})
        chi2 = sums / error**2
        # If no model reaches the expected error, the error is larger.
        scale = max(1.0, float((chi2 / total).min()))
        table = pd.DataFrame(
            {
                "misfit": 100 * np.sqrt(sums / total),
                "score": chi2 / scale
                + (2 * sums.index.to_numpy() - 1) * np.log(size)
                # A measurement left out is not explained.
                + _LEFT_OUT * (size - total),
            }
        ).rename_axis("n_layers")
        best = int(table["score"].idxmin())
        enough = table.loc[best, "misfit"] <= 100 * error
        if n - best >= (1 if enough else 2):
            break
    table["chosen"] = table.index == best
    return best, found[best], table


def weigh(
    fit: Callable[..., Inversion], error: float
) -> tuple[Inversion, NDArray]:
    """Fit again with less weight for the measurements far away.

    A normal measurement keeps 1. After the limit, the weight falls
    with the square of the distance.
    """
    solution = fit()
    weights = np.ones(len(solution.residual))
    for _ in range(_ROUNDS):
        away = np.abs(solution.residual)
        # A general misfit is not a spike: compare with the usual one.
        usual = max(error, 1.4826 * float(np.median(away)))
        new = 1 / np.maximum(1, away / (_SUSPECT * usual)) ** 2
        still = np.abs(new - weights).max() < 0.02
        weights = new
        solution = fit(weights, solution.model)
        if still:
            break
    return solution, weights


def read_fixed(
    fixed: Mapping[str, float] | None, n_layers: int
) -> dict[int, float]:
    """Return the place of each fixed parameter and its logarithm."""
    names = [f"resistivity_{i}" for i in range(1, n_layers + 1)]
    names += [f"thickness_{i}" for i in range(1, n_layers)]
    found = {}
    for name, value in (fixed or {}).items():
        if name not in names:
            raise ValidationError(
                f"`fixed` has no parameter {name!r} with {n_layers} "
                f"layer(s). They are {', '.join(names)}."
            )
        number = isinstance(value, (int, float, np.number))
        if not number or isinstance(value, bool) or not value > 0:
            raise ValidationError(
                f"`fixed` needs a number above 0 for {name!r}, got "
                f"{value!r}."
            )
        found[names.index(name)] = float(np.log(value))
    return found


def find_equivalents(
    model: Any, n_models: int, worse: float, random_state: Any
) -> pd.DataFrame:
    """Draw models from the covariance, and keep those that fit."""
    n = len(model.resistivity_)
    best = np.log(np.append(model.resistivity_, model.thickness_))
    values, axes = np.linalg.eigh(model.covariance_)
    # Directions that the data do not fix can be very long.
    size = np.minimum(np.sqrt(np.maximum(values, 0)), 1.0)
    rng = np.random.default_rng(random_state)
    observed, ab2, mn2, shift, weight = model._used

    def misfit(layers: NDArray) -> float:
        curve = np.log(model._response(layers, ab2, mn2)) + shift
        away = weight * (observed - curve) ** 2
        return float(100 * np.sqrt(away.sum() / weight.sum()))

    reached = misfit(best)
    limit = max((1 + worse) * reached, reached + _CLOSE)
    rows = []
    for step in rng.standard_normal((_DRAWS, len(best))):
        layers = best + axes @ (size * step)
        value = misfit(layers)
        if value <= limit:
            rows.append([*np.exp(layers), value])
            if len(rows) == n_models:
                break
    names = [f"resistivity_{i}" for i in range(1, n + 1)]
    names += [f"thickness_{i}" for i in range(1, n)]
    return pd.DataFrame(rows, columns=[*names, "misfit"])


def find_smooth(model: Any, n_layers: int) -> pd.DataFrame:
    """Return the smoothest ground that explains the sounding.

    The thicknesses are fixed and grow with the depth. The smoothing
    is lowered until the curve fits as well as the layers do, or
    within the error (Occam's inversion).
    """
    observed, ab2, mn2, shift, weight = model._used
    target = max(model.error, 1.1 * model.misfit_ / 100)
    bottom = np.geomspace(
        0.3 * ab2.min(), 0.6 * ab2.max(), n_layers - 1
    )
    thickness = np.diff(bottom, prepend=0)
    if model.array == "wenner" and mn2 is None:
        mn2 = ab2 / 3

    def curve(rho: NDArray) -> NDArray:
        ground = LayeredEarth(np.exp(rho), thickness)
        return np.log(ground.response(ab2, mn2)) + shift

    def misfit(value: NDArray) -> float:
        away = weight * (observed - value) ** 2
        return float(np.sqrt(away.sum() / weight.sum()))

    rough = np.diff(np.eye(n_layers), axis=0)
    rho = np.full(
        n_layers, np.average(observed - shift, weights=weight)
    )
    value = curve(rho)
    best, reached = rho, misfit(value)
    for smoothing in np.geomspace(1e2, 1e-2, 13):
        if reached <= target:
            break
        for _ in range(2):
            slope = np.empty((len(observed), n_layers))
            for j in range(n_layers):
                moved = rho.copy()
                moved[j] += 0.02
                slope[:, j] = (curve(moved) - value) / 0.02
            left = slope.T * weight
            step = np.linalg.solve(
                left @ slope
                + smoothing * rough.T @ rough
                + 1e-9 * np.eye(n_layers),
                left @ (observed - value)
                - smoothing * rough.T @ (rough @ rho),
            )
            rho = rho + np.clip(step, -1, 1)
            value = curve(rho)
            now = misfit(value)
            if now < reached:
                best, reached = rho, now
            if now <= target:
                break
    table = pd.DataFrame(
        {
            "top": np.append(0, bottom),
            "bottom": np.append(bottom, np.inf),
            "resistivity": np.exp(best),
        },
        index=pd.RangeIndex(1, n_layers + 1, name="layer"),
    )
    table.attrs["misfit"] = 100 * reached
    return table
