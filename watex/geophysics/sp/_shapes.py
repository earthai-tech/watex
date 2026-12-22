"""Fit of a few simple sources to a profile."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from ...api.typing import NDArray

# How fast the potential fades around each shape.
SHAPES = {
    "sphere": 1.5,
    "horizontal cylinder": 1.0,
    "vertical cylinder": 0.5,
}
# A residual above this many usual ones counts less.
_LIMIT = 2.5
# Positions and depths tried before the exact search.
_PLACES, _DEPTHS = 60, 24


@dataclass(frozen=True)
class Bodies:
    """Sources that explain a profile.

    ``place`` and ``depth`` have one value for each source, and
    ``size`` two: the horizontal and the vertical part.
    """

    shapes: tuple[str, ...]
    place: NDArray
    depth: NDArray
    size: NDArray
    drift: NDArray
    predicted: NDArray
    weight: NDArray
    cost: float
    error: NDArray


def anomaly(
    x: NDArray, place: float, depth: float, shape: str
) -> NDArray:
    """Return the two unit curves of a source, near 1 at most."""
    away = (x - place) / depth
    fade = (away**2 + 1) ** -SHAPES[shape]
    return np.column_stack([away * fade, fade])


class ShapeFinder:
    """Search of the sources of one profile."""

    def __init__(self, x: NDArray, observed: NDArray, deepest: float):
        self.x, self.observed = x, observed
        length = np.ptp(x)
        self.drift = np.column_stack(
            [np.ones(len(x)), (x - x.mean()) / length]
        )
        # A source that only one station sees can not be told from an
        # error of this station.
        shallow = float(np.median(np.diff(x)))
        self.limits = shallow, max(deepest, 2 * shallow)

    def fit(
        self, old: Bodies | None, shapes: tuple[str, ...]
    ) -> Bodies:
        """Find the sources, starting near those of ``old``."""
        weight = np.ones(len(self.x)) if old is None else old.weight
        start = self._start(old, shapes, weight)
        for _ in range(4):
            found = self._refine(start, shapes, weight)
            left = found.predicted - self.observed
            usual = 1.4826 * np.median(np.abs(left)) + 1e-12
            away = np.maximum(np.abs(left) / usual, 1e-12)
            new = np.minimum(1, (_LIMIT / away) ** 2)
            start = np.concatenate([found.place, np.log(found.depth)])
            if np.abs(new - weight).max() < 0.01:
                break
            weight = new
        return found

    def fit_drift(self, weight: NDArray) -> tuple[NDArray, float]:
        """Return the drift alone, and its cost."""
        return self._linear(np.zeros(0), (), weight)[1:]

    def cost(self, bodies: Bodies, weight: NDArray) -> float:
        """Return the cost of the same shapes with these weights."""
        start = np.concatenate([bodies.place, np.log(bodies.depth)])
        return self._refine(start, bodies.shapes, weight).cost

    def _start(
        self,
        old: Bodies | None,
        shapes: tuple[str, ...],
        weight: NDArray,
    ) -> NDArray:
        count = 0 if old is None else len(old.place)
        known = (
            np.zeros(0)
            if old is None
            else np.concatenate([old.place, np.log(old.depth)])
        )
        if count == len(shapes):
            return known
        root = np.sqrt(weight)[:, None]
        base = np.linalg.qr(
            self._design(known, shapes[:count]) * root
        )[0]
        data = self.observed * root[:, 0]
        data = data - base @ (base.T @ data)
        best, chosen = -1.0, (0.0, 0.0)
        for place in np.linspace(self.x[0], self.x[-1], _PLACES):
            for depth in np.geomspace(*self.limits, _DEPTHS):
                new = anomaly(self.x, place, depth, shapes[-1]) * root
                new = new - base @ (base.T @ new)
                part = np.linalg.qr(new)[0].T @ data
                if part @ part > best:
                    best, chosen = part @ part, (place, depth)
        return np.concatenate(
            [
                known[:count],
                [chosen[0]],
                known[count:],
                [np.log(chosen[1])],
            ]
        )

    def _design(
        self, start: NDArray, shapes: tuple[str, ...]
    ) -> NDArray:
        count = len(shapes)
        curves = [
            anomaly(self.x, start[i], np.exp(start[count + i]), name)
            for i, name in enumerate(shapes)
        ]
        return np.column_stack([self.drift, *curves])

    def _linear(
        self, start: NDArray, shapes: tuple[str, ...], weight: NDArray
    ) -> tuple[NDArray, NDArray, float]:
        """The sizes are linear, so no search is needed for them."""
        design = self._design(start, shapes)
        root = np.sqrt(weight)
        size = np.linalg.lstsq(
            design * root[:, None], self.observed * root, rcond=1e-10
        )[0]
        predicted = design @ size
        left = predicted - self.observed
        return size, predicted, float(weight @ left**2)

    def _refine(
        self, start: NDArray, shapes: tuple[str, ...], weight: NDArray
    ) -> Bodies:
        count, root = len(shapes), np.sqrt(weight)
        unit = np.repeat([np.ptp(self.x), 1.0], count)

        def left(guess: NDArray) -> NDArray:
            predicted = self._linear(guess * unit, shapes, weight)[1]
            return (predicted - self.observed) * root

        low = np.repeat([self.x[0], np.log(self.limits[0])], count)
        high = np.repeat([self.x[-1], np.log(self.limits[1])], count)
        guess = np.clip(start, low + 1e-9, high - 1e-9)
        found = least_squares(
            left,
            guess / unit,
            bounds=(low / unit, high / unit),
            max_nfev=60,
        )
        model = found.x * unit
        size, predicted, cost = self._linear(model, shapes, weight)
        free = max(weight.sum() - 2 - 4 * count, 1)
        spread = np.linalg.pinv(found.jac.T @ found.jac)
        error = np.sqrt(np.diag(spread) * cost / free) * unit
        depth = np.exp(model[count:])
        error[count:] *= depth
        return Bodies(
            shapes=shapes,
            place=model[:count],
            depth=depth,
            size=size[2:].reshape(count, 2),
            drift=size[:2],
            predicted=predicted,
            weight=weight,
            cost=cost,
            error=error.reshape(2, count),
        )
