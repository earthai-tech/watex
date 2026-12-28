from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.linalg import (
    cho_factor,
    cho_solve,
    cholesky_banded,
    solve_triangular,
)

from ..api.progress import current_tracker
from ..api.typing import NDArray

# Amounts of smoothing that are tried, sideways and downwards.
_SIDEWAYS = np.geomspace(1, 1e5, 17)
_DOWNWARDS = np.geomspace(1e-3, 1e2, 11)
# From here on, a block is like the one above it. Real ground is never
# as regular as the perfect layers that the data can ask for, so half
# of the models keep this belief.
_ALIKE = 1.0
# Without data, a row of blocks stays this close to the usual value
# (logarithm). It is for the row and not for each block: else a layer
# that differs along the whole line would seem impossible.
_FAR = 2.5
# Changes of the answer below this part of the error do not count.
_STILL = 0.1
_CENTER_ITER, _MAX_ITER, _TURNS = 6, 8, 30
# A pair this much less likely than the best (logarithm) is left out.
_RARE = 7.0
_LONGEST = 3.0
_PARTS = (1, 0.5, 0.2, 0.05)

# Two functions, `predict` and `derive`.
Physics = tuple[
    Callable[[NDArray], NDArray],
    Callable[[NDArray], tuple[NDArray, NDArray]],
]
Vary = Callable[[int], Physics]


@dataclass(frozen=True)
class Ensemble:
    """Many models that explain the same data.

    Attributes
    ----------
    models : ndarray of shape (n_models, n_blocks)
        One model in each row, in logarithm.
    misfit : ndarray
        RMS difference to the data of each one, in errors.
    center : ndarray
        The most likely model.
    span : tuple
        The percentiles of the models that make a range of 90 percent.
        They are farther out when the models come from two beliefs, so
        that the range holds the one of each belief.
    """

    models: NDArray
    misfit: NDArray
    center: NDArray
    span: tuple[float, float, float] = (5, 50, 95)


class _Prior:
    """What is known of the blocks before the data.

    Neighbors are alike. How much is one number sideways and another
    downwards, because the ground is often in layers.
    """

    def __init__(self, links: NDArray, columns: int) -> None:
        self.size = np.abs(links).max(axis=1)
        self.first = (links < 0).argmax(axis=1)
        self.last = (links > 0).argmax(axis=1)
        self.tie = 1 / _FAR**2 / columns
        self.down = self.last - self.first == columns
        self.count = links.shape[1]
        rows = self.count // columns
        # Counted column by column, neighbors are close together, so
        # the matrix is a thin band.
        order = np.arange(self.count).reshape(rows, columns).T.ravel()
        place = np.argsort(order)
        ends = place[self.first], place[self.last]
        self._band = np.abs(ends[1] - ends[0]), np.minimum(*ends)
        self._ends = ends
        self._rows = max(rows, 1)

    def weight(self, side: float, down: float) -> NDArray:
        """Weight of each pair of neighbors."""
        return np.where(self.down, down, side) * self.size**2

    def _diagonal(
        self, weight: NDArray, ends: tuple[NDArray, NDArray]
    ) -> NDArray:
        total = sum(
            np.bincount(end, weight, self.count) for end in ends
        )
        return total + self.tie

    def matrix(self, weight: NDArray) -> NDArray:
        """Return the inverse of the covariance of the blocks."""
        out = np.zeros((self.count, self.count))
        out[self.first, self.last] = -weight
        out[self.last, self.first] = -weight
        np.fill_diagonal(
            out, self._diagonal(weight, (self.first, self.last))
        )
        return out

    def half_logdet(self, weight: NDArray) -> float:
        thin = np.zeros((self._rows + 1, self.count))
        thin[self._band] = -weight
        thin[0] = self._diagonal(weight, self._ends)
        low = cholesky_banded(thin, lower=True)
        return float(np.log(low[0]).sum())

    def draw(
        self, weight: NDArray, random: np.random.Generator
    ) -> NDArray:
        """Draw random numbers with this matrix as covariance."""
        jump = random.standard_normal(len(weight)) * np.sqrt(weight)
        return (
            np.bincount(self.last, jump, self.count)
            - np.bincount(self.first, jump, self.count)
            + random.standard_normal(self.count) * np.sqrt(self.tie)
        )


class _Slope:
    """Derivatives that learn from each step (Broyden's method).

    What they learn is kept apart, as a few pairs of vectors: it is
    much faster than new derivatives.
    """

    def __init__(self, first: NDArray) -> None:
        self._first = first
        self._pairs: list[tuple[NDArray, NDArray]] = []

    def __call__(self, step: NDArray) -> NDArray:
        out = self._first @ step
        for change, way in self._pairs:
            out = out + change * (way @ step)
        return out

    def back(self, left: NDArray) -> NDArray:
        """Multiply by the transpose."""
        out = self._first.T @ left
        for change, way in self._pairs:
            out = out + way * (change @ left)
        return out

    def learn(self, step: NDArray, change: NDArray) -> None:
        """Agree with the change that this step really made."""
        size = step @ step
        if size > 0:
            wrong = change - self(step)
            self._pairs.append((wrong, step / size))


def _solve(
    multiply: Callable[[NDArray], NDArray],
    right: NDArray,
    factor: tuple[NDArray, bool],
) -> NDArray:
    """Solve a system near the one of ``factor``.

    Conjugate gradients need only a few turns, because what the
    derivatives learned changes the system in a few directions.
    """
    out = np.zeros_like(right)
    left, way, before = right, np.zeros_like(right), 1.0
    for _ in range(_TURNS):
        near = cho_solve(factor, left)
        size = left @ near
        way = near + size / before * way
        there = multiply(way)
        part = size / (way @ there)
        out, left = out + part * way, left - part * there
        before = size
        if np.linalg.norm(left) <= 1e-6 * np.linalg.norm(right):
            break
    return out


def explore_smooth(
    predict: Callable[[NDArray], NDArray],
    derive: Callable[[NDArray], tuple[NDArray, NDArray]],
    observed: NDArray,
    *,
    error: NDArray,
    links: NDArray,
    columns: int,
    start: NDArray,
    model: NDArray,
    count: int,
    random: np.random.Generator,
    vary: Vary | None = None,
) -> Ensemble:
    """Find many models that explain the same data.

    Each one is the best model for the data and the smoothness after
    both got a random error of their own size (randomize, then
    optimize). The data choose how smooth the models are.

    With the errors of real measurements, the data can choose thin
    layers that go up and down, and nothing else. Then half of the
    models come from the smoothings where neighbors are alike, so the
    models do not all share the same mistake.

    Parameters
    ----------
    predict, derive : callable
        As in :func:`~watex.inversion.invert_smooth`.
    observed, error : ndarray
        The data and their errors.
    links : ndarray of shape (n_links, n_blocks)
        Differences between neighbors, numbered row by row.
    columns : int
        Blocks in each row.
    start : ndarray
        Usual value of the blocks (logarithm).
    model : ndarray
        A model that explains the data, to begin from.
    count : int
        Number of models.
    random : numpy.random.Generator
    vary : callable, optional
        For a physics that is not sure itself: gives the ``predict``
        and the ``derive`` of the model of this number, from 0. So
        what the physics does not know is in the range too.

    Returns
    -------
    Ensemble
    """
    prior = _Prior(links, columns)
    pull = start * prior.tie
    quiet = np.zeros(len(observed))

    def follow(
        model: NDArray,
        response: NDArray,
        slope: NDArray,
        noise: NDArray,
        push: NDArray,
        tied: NDArray,
        factor: tuple[NDArray, bool],
        predict: Callable[[NDArray], NDArray] = predict,
    ) -> tuple[NDArray, NDArray]:
        """Go down to the best model for this noise and this push."""
        enough = max(1.0, _STILL**2 * len(observed))

        def price(model: NDArray, left: NDArray) -> float:
            return left @ left + model @ (tied @ model - 2 * push)

        left = (observed - response) / error + noise
        now = price(model, left)
        along = _Slope(slope)
        for turn in range(_MAX_ITER):
            fall = along.back(left) + push - tied @ model
            step = _solve(
                lambda way: along.back(along(way)) + tied @ way,
                fall,
                factor,
            )
            if turn and step @ fall < enough:
                break
            longest = np.abs(step).max()
            step *= min(1, _LONGEST / max(longest, 1e-12))
            before = now
            # A long step usually goes too far.
            for part in _PARTS[int(longest > 1) :]:
                reply = predict(model + part * step)
                left_there = (observed - reply) / error + noise
                there = price(model + part * step, left_there)
                if there < now:
                    along.learn(part * step, left - left_there)
                    model, response = model + part * step, reply
                    left, now = left_there, there
                    break
            if before - now < enough:
                break
        return model, response

    def weigh(
        square: NDArray,
        toward: NDArray,
        begin: tuple[int, int],
        least: int,
    ) -> dict[tuple[int, int], float]:
        """Return the log chance of the data for the likely pairs.

        It begins from one pair and goes on around those that are
        likely, because each pair takes time. ``least`` is the first
        amount downwards that is allowed.
        """
        out: dict[tuple[int, int], float] = {}
        ahead = {begin}
        while ahead:
            for i, j in ahead:
                weight = prior.weight(_SIDEWAYS[i], _DOWNWARDS[j])
                low = np.linalg.cholesky(square + prior.matrix(weight))
                seen = solve_triangular(low, toward, lower=True)
                out[i, j] = float(
                    prior.half_logdet(weight)
                    - np.log(np.diag(low)).sum()
                    + seen @ seen / 2
                )
            top = max(out.values())
            likely = [p for p, v in out.items() if v > top - _RARE]
            ahead = {
                (i + down, j + right)
                for i, j in likely
                for down, right in ((0, 1), (1, 0), (0, -1), (-1, 0))
                if 0 <= i + down < len(_SIDEWAYS)
                and least <= j + right < len(_DOWNWARDS)
            } - set(out)
        return {pair: value - top for pair, value in out.items()}

    def settle(model: NDArray, least: int) -> tuple[Any, ...]:
        """Find the most likely model, and what is around it."""
        pair = (
            len(_SIDEWAYS) // 2,
            max(len(_DOWNWARDS) // 2, least),
        )
        response, change = derive(model)
        with current_tracker().stage(
            "best section", _CENTER_ITER
        ) as progress:
            for turn in range(_CENTER_ITER + 1):
                slope = change / error[:, None]
                square = slope.T @ slope
                aim = (observed - response) / error + slope @ (
                    model - start
                )
                chance = weigh(square, slope.T @ aim, pair, least)
                if turn == _CENTER_ITER:
                    break
                pair = max(chance, key=chance.__getitem__)
                tied = prior.matrix(
                    prior.weight(
                        _SIDEWAYS[pair[0]], _DOWNWARDS[pair[1]]
                    )
                )
                factor = cho_factor(square + tied, lower=True)
                found, reply = follow(
                    model, response, slope, quiet, pull, tied, factor
                )
                moved = np.sqrt(
                    np.mean(((reply - response) / error) ** 2)
                )
                progress.step(moved=float(moved))
                far = np.abs(found - model).max()
                if moved < _STILL and far < 2 * _STILL:
                    break
                model = found
                response, change = derive(model)
        return model, response, slope, square, chance

    def draw(around: tuple[Any, ...], count: int) -> None:
        """Add models around the most likely one."""
        model, response, slope, square, chance = around
        pairs = list(chance)
        odds = np.exp([chance[pair] for pair in pairs])
        picks = random.choice(len(pairs), count, p=odds / odds.sum())
        with current_tracker().stage(
            "sections", count, lines=False
        ) as progress:
            for pick in np.unique(picks):
                i, j = pairs[pick]
                weight = prior.weight(_SIDEWAYS[i], _DOWNWARDS[j])
                tied = prior.matrix(weight)
                factor = cho_factor(square + tied, lower=True)
                for _ in range(int((picks == pick).sum())):
                    own = predict
                    if vary is not None:
                        own, derive_own = vary(len(models))
                        response, change = derive_own(model)
                        slope = change / error[:, None]
                        factor = cho_factor(
                            slope.T @ slope + tied, lower=True
                        )
                    drawn, reply = follow(
                        model,
                        response,
                        slope,
                        random.standard_normal(len(observed)),
                        prior.draw(weight, random) + pull,
                        tied,
                        factor,
                        own,
                    )
                    models.append(drawn)
                    left = (observed - reply) / error
                    misfit.append(np.sqrt(np.mean(left**2)))
                    progress.step(misfit=float(misfit[-1]))

    models: list[NDArray] = []
    misfit: list[float] = []
    free = settle(model, 0)
    center, *_, chance = free
    alike = int(np.searchsorted(_DOWNWARDS, _ALIKE * 0.99))
    odds = {pair: np.exp(value) for pair, value in chance.items()}
    apart = sum(value for (_, j), value in odds.items() if j < alike)
    two = alike < len(_DOWNWARDS) and apart > sum(odds.values()) / 2
    if two:
        draw(free, count - count // 2)
        draw(settle(model, alike), count // 2)
    else:
        draw(free, count)
    return Ensemble(
        np.array(models),
        np.array(misfit),
        center,
        (2.5, 50, 97.5) if two else (5, 50, 95),
    )
