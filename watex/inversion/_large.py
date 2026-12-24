"""Inversion of a volume: too many blocks for a full matrix."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np
from scipy.sparse import csr_array

from ..api.progress import current_tracker
from ..api.typing import NDArray
from ._smooth import _EDGE, _GAIN, _TIE, _WARM, SmoothInversion, _trust

__all__ = ["invert_large"]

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
    """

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
) -> SmoothInversion:
    """Decrease the smoothing until the data are explained."""
    model, history = start, []
    response, change = derive(model)
    amount, converged, slow = np.inf, False, 0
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
            problem = _Problem(change, part, links, tie)
            aim = part * (
                observed - response + change @ (model - start)
            )
            if count == 0:
                amount = first * problem.balance
            else:
                amount = amount / cooler
            target = max(1.0, _ASKED * size)
            step = model - start
            for _ in range(8):
                step = problem.solve(aim, amount, step)
                gap = aim - part * (change @ step.astype(np.float32))
                found = float(np.sqrt(gap @ gap / weight.sum()))
                if found >= 0.95 * target:
                    break
                # Smoother: this would follow the noise.
                amount *= 2
            step = np.clip(start + step - model, -_JUMP, _JUMP)
            for reduced in (1.0, 0.5, 0.2):
                tried = model + reduced * step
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
            enough = 2 if history[-1] > _CLOSE else 1
            if history[-1] <= 1.05 or (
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
    ) -> None:
        self.change, self.part = change, part
        rough = (links.T @ (links * tie[:, None])).tocsr()
        self.rough = rough / rough.diagonal().mean()
        self.own = np.zeros(change.shape[1])
        # In parts, to need no copy of the derivatives.
        for i in range(0, len(change), 2000):
            some = change[i : i + 2000] * part[i : i + 2000, None]
            self.own += (some**2).sum(axis=0)
        self.balance = float(self.own.mean())

    def solve(
        self, aim: NDArray, amount: float, start: NDArray
    ) -> NDArray:
        """Return the model for an amount of smoothing."""
        ease = 1 / (self.own + amount * (self.rough.diagonal() + _TIE))

        def push(model: NDArray) -> NDArray:
            seen = self.change @ model.astype(np.float32)
            back = self.change.T @ (self.part**2 * seen)
            smooth = self.rough @ model + _TIE * model
            return back + amount * smooth

        right = self.change.T @ (self.part * aim).astype(np.float32)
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
