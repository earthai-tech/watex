"""Types of ground, that can overlap: fuzzy c-means."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...api.typing import NDArray
from ...exceptions import SurveyError

_STARTS = 5
_STEPS = 200
_STILL = 1e-4


@dataclass
class Types:
    """Centers of the types, in properties of the same width."""

    centers: NDArray
    middle: NDArray
    width: NDArray
    fuzziness: float

    def share(self, features: NDArray) -> NDArray:
        """Return how much each point belongs to each type."""
        place = (features - self.middle) / self.width
        return _share(place, self.centers, self.fuzziness)[0]

    def center(self, features: NDArray, share: NDArray) -> NDArray:
        """Return the mean of the points of each type."""
        weight = share**self.fuzziness
        return (weight.T @ features) / weight.sum(axis=0)[:, None]


def find_types(
    features: NDArray,
    count: int,
    fuzziness: float,
    random: np.random.RandomState,
) -> Types:
    """Group the points that are alike, from several starts."""
    if len(features) < 5 * count:
        raise SurveyError(
            f"{len(features)} points are not enough for {count} types "
            "of ground. Reduce `n_types`."
        )
    middle, width = features.mean(axis=0), features.std(axis=0)
    if not width.all():
        raise SurveyError(
            "A property has the same value everywhere, so it can not "
            "make types."
        )
    place = (features - middle) / width
    found = [
        _group(place, count, fuzziness, random) for _ in range(_STARTS)
    ]
    centers, _ = min(found, key=lambda one: one[1])
    # From the least to the most resistive.
    centers = centers[np.argsort(centers[:, 0])]
    return Types(centers, middle, width, fuzziness)


def _group(
    place: NDArray,
    count: int,
    fuzziness: float,
    random: np.random.RandomState,
) -> tuple[NDArray, float]:
    centers = _start(place, count, random)
    for _ in range(_STEPS):
        share, far = _share(place, centers, fuzziness)
        weight = share**fuzziness
        moved = (weight.T @ place) / weight.sum(axis=0)[:, None]
        still = np.abs(moved - centers).max() < _STILL
        centers = moved
        if still:
            break
    share, far = _share(place, centers, fuzziness)
    return centers, float((share**fuzziness * far).sum())


def _start(
    place: NDArray, count: int, random: np.random.RandomState
) -> NDArray:
    """Draw centers that are far from each other."""
    centers = [place[random.randint(len(place))]]
    while len(centers) < count:
        far = ((place[:, None] - np.array(centers)) ** 2).sum(axis=2)
        far = far.min(axis=1)
        chosen = random.choice(len(place), p=far / far.sum())
        centers.append(place[chosen])
    return np.array(centers)


def _share(
    place: NDArray, centers: NDArray, fuzziness: float
) -> tuple[NDArray, NDArray]:
    far = ((place[:, None] - centers) ** 2).sum(axis=2) + 1e-12
    # In logarithms: a fuzziness near 1 gives very large powers.
    power = -np.log(far) / (fuzziness - 1)
    share = np.exp(power - power.max(axis=1, keepdims=True))
    return share / share.sum(axis=1, keepdims=True), far
