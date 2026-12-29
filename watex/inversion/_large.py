"""Inversion of a volume: too many blocks for a full matrix."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from scipy.sparse import csr_array

from ..api.progress import current_tracker
from ..api.typing import NDArray
from ._smooth import _EDGE, _GAIN, _TIE, _WARM, SmoothInversion, _trust

__all__ = ["Hold", "describe_large", "invert_large"]

# The first amount of smoothing, compared with the data, and how much
# it can decrease at each iteration.
_FIRST, _COOLER = 0.3, 6.0
# Noisy data can stop these fast steps far from the answer. If so many
# errors are left, begin again with smoother and slower ones.
_LOST, _SLOWLY = 3.0, (10.0, 3.0)
# With fewer errors than this, the data are nearly explained.
_CLOSE = 1.5
# The iterations after which a new search is decided.
_SOON = 3
# The misfit that is asked from one iteration, as a part of the last.
_ASKED = 0.4
# Steps of the linear problem, and when it is solved.
_STEPS, _SMALL = 60, 3e-3
_JUMP = 2.5
# When a step explains much less than the linear problem promised, the
# next ones decrease the smoothing less: it stays simpler.
_PROMISE, _GENTLY = 1.15, 2.5
# Weight of a known value for each part of smoothing.
_HELD = 0.1


@dataclass(frozen=True)
class Hold:
    """What is known before a large inversion.

    Attributes
    ----------
    value, error : ndarray, optional
        For each block, a known logarithm and its error, infinite
        where nothing is known.
    stay : float, default=0
        How strongly the model stays near the first one, compared
        with the smoothing.
    bounds : tuple of float, optional
        Lowest and highest logarithm.
    scale : float, default=1
        Smoothing, compared with the amount that the data choose.
    enough : float, optional
        Stop when the usual difference to the data is below this.
    """

    value: NDArray | None = None
    error: NDArray | None = None
    stay: float = 0.0
    bounds: tuple[float, float] | None = None
    scale: float = 1.0
    enough: float | None = None


def invert_large(
    derive: Callable[[NDArray], tuple[NDArray, NDArray]],
    observed: NDArray,
    *,
    error: NDArray,
    links: csr_array,
    start: NDArray,
    robust: bool = True,
    blocky: bool = False,
    max_iter: int = 10,
    hold: Hold | None = None,
) -> SmoothInversion:
    """Find the smoothest volume that explains the data.

    As :func:`invert_smooth`, but the linear problem is solved step by
    step, with conjugate gradients. The smoothing decreases until the
    data are explained within their errors. If much is left, a second
    search begins from a smoother ground, and the best one is kept.

    Parameters
    ----------
    derive : callable
        Response of a model and its derivatives, as logarithms.
    observed, error : ndarray
        Data and their usual error.
    links : sparse array of shape (n_links, n_blocks)
        Differences between neighbors that must stay small.
    start : ndarray
        First model.
    robust, blocky, max_iter
        As in :func:`invert_smooth`.
    hold : Hold, optional
        What is known of the ground, and finer settings.
    """
    hold = hold or Hold()

    def search(
        first: float, cooler: float, lost: float = np.inf
    ) -> SmoothInversion:
        return _search(
            derive,
            observed,
            error,
            links,
            start,
            robust,
            blocky,
            max_iter,
            first,
            cooler,
            lost,
            hold,
        )

    found = search(_FIRST, _COOLER, _LOST)
    if not found.history or found.history[-1] > _LOST:
        current_tracker().info(
            "much is left: again, from a smoother ground"
        )
        # The derivatives fill the memory.
        found = replace(found, change=found.change[:0])
        again = search(*_SLOWLY)
        if _left(again, observed, error) < _left(
            found, observed, error
        ):
            found = again
        else:
            again = None
            found = replace(found, change=derive(found.model)[1])
    return found


def _left(
    found: SmoothInversion, observed: NDArray, error: NDArray
) -> float:
    """Return the middle residual, which no weight changes."""
    left = (observed - found.predicted) / error
    return float(np.median(np.abs(left)))


def _search(
    derive: Callable[[NDArray], tuple[NDArray, NDArray]],
    observed: NDArray,
    error: NDArray,
    links: csr_array,
    start: NDArray,
    robust: bool,
    blocky: bool,
    max_iter: int,
    first: float,
    cooler: float,
    lost: float,
    hold: Hold,
) -> SmoothInversion:
    """Decrease the smoothing until the data are explained."""
    model, history = start, []
    response, change = derive(model)
    amount, converged, slow = np.inf, False, 0
    pace = cooler
    with current_tracker().stage("inversion", max_iter) as progress:
        for count in range(max_iter):
            left = (observed - response) / error
            weight = _trust(left) if robust else np.ones(len(left))
            part = (np.sqrt(weight) / error).astype(np.float32)
            size = _size(left, weight)
            steep = links @ model
            tie = (
                1 / np.sqrt(steep**2 + _EDGE**2)
                if blocky
                else np.ones(len(steep))
            )
            problem = _Problem(change, part, links, tie, hold)
            known = problem.aim(start)
            aim = part * (
                observed - response + change @ (model - start)
            )
            if count == 0:
                amount = first * problem.balance
            else:
                amount = amount / pace
            target = max(np.sqrt(hold.scale), _ASKED * size)
            step = model - start
            for _ in range(8):
                step = problem.solve(aim, amount, step, known)
                gap = aim - part * (change @ step.astype(np.float32))
                found = float(np.sqrt(gap @ gap / weight.sum()))
                if found >= 0.95 * target:
                    break
                # Smoother: this would follow the noise.
                amount *= 2
            step = np.clip(start + step - model, -_JUMP, _JUMP)
            for reduced in (1.0, 0.5, 0.2):
                tried = model + reduced * step
                if hold.bounds is not None:
                    tried = np.clip(tried, *hold.bounds)
                answer, slopes = derive(tried)
                gap = (observed - answer) / error
                after = _size(gap, weight)
                if after < size:
                    break
            else:
                converged = True
                progress.step(
                    misfit=size, change=0.0, smoothing=amount
                )
                break
            model, response, change = tried, answer, slopes
            good = after <= _PROMISE * max(found, target)
            pace = cooler if good else min(cooler, _GENTLY)
            left = gap
            weight = _trust(left) if robust else np.ones(len(left))
            history.append(_size(left, weight))
            moved = float(np.sqrt(np.mean((reduced * step) ** 2)))
            progress.step(
                misfit=history[-1], change=moved, smoothing=amount
            )
            if len(history) == _SOON and history[-1] > lost:
                break
            gain = 1 - history[-1] / size
            # A shortened step says nothing about the next ones. Far
            # from the data, a slow step can come before a fast one.
            slow = slow + 1 if gain < _GAIN and reduced == 1 else 0
            rest = _size(left * error, weight)
            if hold.enough is not None and rest <= hold.enough:
                converged = True
                break
            enough = 2 if history[-1] > _CLOSE else 1
            if history[-1] <= 1.05 * np.sqrt(hold.scale) or (
                slow >= enough and count >= _WARM
            ):
                converged = True
                break
        progress.end(
            "converged" if converged else "stopped at `max_iter`"
        )
    left = (observed - response) / error
    return SmoothInversion(
        model=model,
        predicted=response,
        weight=_trust(left) if robust else np.ones(len(left)),
        change=change,
        history=history,
        converged=converged,
        amount=float(amount),
    )


def _size(left: NDArray, weight: NDArray) -> float:
    return float(np.sqrt(np.average(left**2, weights=weight)))


class _Problem:
    """A linear problem with its smoothing."""

    def __init__(
        self,
        change: NDArray,
        part: NDArray,
        links: csr_array,
        tie: NDArray,
        hold: Hold,
    ) -> None:
        self.change, self.part = change, part
        self.tie = _TIE + hold.stay
        self.known = np.zeros(change.shape[1])
        self.value = self.known
        if hold.value is not None:
            self.known = 1 / hold.error**2
            self.value = np.where(self.known > 0, hold.value, 0.0)
        rough = (links.T @ (links * tie[:, None])).tocsr()
        self.rough = rough / rough.diagonal().mean()
        self.own = np.zeros(change.shape[1])
        # In parts, to need no copy of the derivatives.
        for i in range(0, len(change), 2000):
            some = change[i : i + 2000] * part[i : i + 2000, None]
            self.own += (some**2).sum(axis=0)
        self.balance = float(self.own.mean())

    def aim(self, start: NDArray) -> NDArray:
        """Return what pulls the blocks to their known values."""
        return self.known * (self.value - start)

    def solve(
        self,
        aim: NDArray,
        amount: float,
        start: NDArray,
        known: NDArray | float = 0.0,
    ) -> NDArray:
        """Return the model for an amount of smoothing."""
        # A known value must also be stronger than the smoothing.
        held = 1 + _HELD * amount
        fixed = held * self.known
        ease = 1 / (
            self.own
            + fixed
            + amount * (self.rough.diagonal() + self.tie)
        )

        def push(model: NDArray) -> NDArray:
            seen = self.change @ model.astype(np.float32)
            back = self.change.T @ (self.part**2 * seen)
            smooth = self.rough @ model + self.tie * model
            return back + fixed * model + amount * smooth

        right = self.change.T @ (self.part * aim).astype(np.float32)
        right = right + held * known
        out = start.astype(float)
        left = right - push(out)
        way = near = ease * left
        power = left @ near
        first = right @ (ease * right)
        for _ in range(_STEPS):
            if power <= _SMALL**2 * first:
                break
            along = push(way)
            far = power / (way @ along)
            out = out + far * way
            left = left - far * along
            near = ease * left
            power, before = left @ near, power
            way = near + power / before * way
        return out


def describe_large(
    found: SmoothInversion,
    error: NDArray,
    links: csr_array,
    group: NDArray,
    *,
    blocky: bool = False,
    hold: Hold | None = None,
) -> tuple[NDArray, NDArray, NDArray]:
    """Return how well a large inversion knows each part.

    Parameters
    ----------
    found : SmoothInversion
        What :func:`invert_large` found.
    error, links, blocky, hold
        As for the inversion.
    group : ndarray of int
        Part of each block. All the parts together must be few enough
        for a full matrix.

    Returns
    -------
    spread : ndarray
        For each part, the standard deviation of its logarithm, if the
        ground is as smooth as the model.
    resolution : ndarray
        How much of a change of this part the inversion would find at
        its place, from 0 to 1.
    noise : ndarray
        How much the errors of the data alone move the logarithm.
    """
    steep = links @ found.model
    tie = (
        1 / np.sqrt(steep**2 + _EDGE**2)
        if blocky
        else np.ones(len(steep))
    )
    part = (np.sqrt(found.weight) / error).astype(np.float32)
    # More is left than the errors say: they were too small.
    left = found.history[-1] if found.history else 1.0
    part = part / np.float32(max(left, 1.0))
    problem = _Problem(found.change, part, links, tie, hold or Hold())
    count = int(group.max()) + 1
    join = csr_array(
        (np.ones(len(group)), (np.arange(len(group)), group)),
        shape=(len(group), count),
    )
    known = np.zeros((count, count))
    for i in range(0, len(part), 2000):
        rows = slice(i, i + 2000)
        some = (found.change[rows] * part[rows, None]) @ join
        known += some.T.astype(np.float32) @ some
    whole = join.T @ problem.rough @ join
    whole = found.amount * whole.toarray()
    whole[np.diag_indices(count)] += join.T @ (
        (1 + _HELD * found.amount) * problem.known
        + found.amount * problem.tie
    )
    inverse = np.linalg.inv(known + whole)
    spread = np.sqrt(np.diag(inverse))
    resolution = np.clip((inverse * known).sum(axis=1), 0, 1)
    moved = ((inverse @ known) * inverse).sum(axis=1)
    return spread, resolution, np.sqrt(np.maximum(moved, 0))
