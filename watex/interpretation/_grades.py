"""Grade of each cell, from the boreholes and the lines."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky
from scipy.spatial.distance import cdist

from ..api.typing import NDArray

# Distances of correlation that are tried, as parts of the site.
_REACHES = (0.04, 0.08, 0.15, 0.3, 0.6)
# Part of the variance that changes from one sample to the next.
_NUGGETS = (0.05, 0.2, 0.45)
# What to expect before the boreholes, for the readings of
# `read_lines`: a grade that follows the excess of chargeability, and
# nothing from the resistivity.
_EXPECTED, _DOUBT = 1.0, 0.5
# The least deviation of a grade score. Boreholes that all missed the
# ore do not prove that the grade is the same everywhere.
_SPREAD = 0.8
# Samples of one borehole repeat each other, so they count for less.
_TEMPER = 0.05
# The same for the slope. It must hear the boreholes that find poor
# ground under a strong chargeability, such as pyrite without copper.
_HEARD = 0.3
# Ground without chargeability has no sulfide ore. This holds the
# grade there when all the boreholes are in the ore.
_LOW = 0.5
# Weight of the first guess of the variance, in samples.
_FIRM = 4.0
# Part of the block without ore, and how fine the reading is.
_GROUND, _PARTS = 0.4, 8
_WAVES = 600
_AT_ONCE = 20000
# Cells whose waves fit in the fast memory of a processor.
_IN_CACHE = 256


class Model(NamedTuple):
    """One way in which the grade can change in the ground."""

    reach: float
    nugget: float
    chance: float
    factor: tuple[NDArray, bool]
    # Coefficients of the readings: their mean and their root.
    slope: NDArray
    root: NDArray
    size: float
    samples: float


class Learned(NamedTuple):
    """The boreholes, and all the models that explain them."""

    place: NDArray
    score: NDArray
    reading: NDArray
    center: float
    scale: float
    models: list[Model]


def read_lines(charge: NDArray, resistivity: NDArray) -> NDArray:
    """Turn the values of the lines into what follows the grade.

    The ground without ore has a chargeability too, so only what is
    over it counts. The unit does not matter: a field instrument reads
    less than the full chargeability, and the phase is in mrad.
    """
    ground, strong = np.quantile(charge, [_GROUND, 0.99])
    unit = max((strong - ground) / _PARTS, 1e-6)
    over = np.log1p(np.maximum(charge - ground, 0) / unit)
    rho = np.log(resistivity)
    rho = (rho - rho.mean()) / max(rho.std(), 1e-9)
    return np.column_stack([over, rho])


def learn(
    place: NDArray, score: NDArray, reading: NDArray, poor: float
) -> Learned:
    """Find the models, and how likely each one is.

    ``score`` is the logarithm of the grade, and ``reading`` comes
    from :func:`read_lines`. ``poor`` is the score to expect in the
    ground without ore.
    """
    center = float(score.mean())
    scale = max(float(score.std()), _SPREAD)
    y = (score - center) / scale
    trend = _add_constant(reading)
    prior = np.full(trend.shape[1], (scale / _DOUBT) ** 2)
    prior[0] = (scale / _LOW) ** 2
    guess = np.zeros(len(prior))
    guess[0] = (poor - center) / scale
    guess[1] = _EXPECTED / scale
    apart = cdist(place, place)
    size = float(np.linalg.norm(np.ptp(place, axis=0)))
    models, scores = [], []
    for reach in _REACHES:
        for nugget in _NUGGETS:
            link = (1 - nugget) * np.exp(-apart / (reach * size))
            link[np.diag_indices(len(y))] += nugget
            factor = cho_factor(link, lower=True)
            solved = cho_solve(factor, trend)
            inner = _HEARD * trend.T @ solved + np.diag(prior)
            goal = _HEARD * solved.T @ y + prior * guess
            slope = np.linalg.solve(inner, goal)
            rest = y - trend @ slope
            left = (
                _TEMPER * rest @ cho_solve(factor, rest)
                + (slope - guess) ** 2 @ prior
            )
            samples = _FIRM + _TEMPER * len(y)
            variance = (_FIRM + max(left, 0)) / samples
            scores.append(
                -_TEMPER * np.log(np.diag(factor[0])).sum()
                - np.linalg.slogdet(inner)[1] / 2
                - samples / 2 * np.log(variance)
            )
            root = np.linalg.inv(cholesky(inner, lower=True)).T
            models.append(
                Model(
                    *(reach * size, nugget, 0.0, factor, slope),
                    *(root, np.sqrt(variance), samples),
                )
            )
    chance = np.exp(np.array(scores) - max(scores))
    chance /= chance.sum()
    models = [
        m._replace(chance=float(c))
        for m, c in zip(models, chance, strict=True)
    ]
    return Learned(place, score, reading, center, scale, models)


def _add_constant(reading: NDArray) -> NDArray:
    return np.column_stack([np.ones(len(reading)), reading])


def draw(
    learned: Learned,
    place: NDArray,
    reading: NDArray,
    count: int,
    random: np.random.Generator,
    caution: float = 1.0,
) -> NDArray:
    """Return possible scores of the cells, one row for each draw.

    ``caution`` makes the doubt larger than the models say.
    """
    chances = [m.chance for m in learned.models]
    which = np.sort(random.choice(len(chances), count, p=chances))
    out = np.empty((count, len(place)), dtype=np.float32)
    origin = learned.place.mean(axis=0)
    known = _add_constant(learned.reading)
    wanted = _add_constant(reading)
    y = (learned.score - learned.center) / learned.scale
    for i in np.unique(which):
        model, some = learned.models[i], which == i
        n = int(some.sum())
        # The variance is not known exactly either.
        size = (
            caution
            * model.size
            * np.sqrt(
                model.samples / random.chisquare(model.samples, n)
            )
        )
        slope = model.slope[:, None] + model.root @ (
            random.standard_normal((len(model.slope), n)) * size
        )
        field = _make_field(model, n, random, origin)
        noise = random.standard_normal((len(y), n))
        free = size * (
            field(learned.place) + np.sqrt(model.nugget) * noise
        )
        gap = cho_solve(
            model.factor, y[:, None] - known @ slope - free
        )
        for k in range(0, len(place), _AT_ONCE):
            part = slice(k, k + _AT_ONCE)
            toward = (1 - model.nugget) * np.exp(
                -cdist(place[part], learned.place) / model.reach
            )
            out[np.flatnonzero(some), part] = (
                wanted[part] @ slope
                + size * field(place[part])
                + toward @ gap
            ).T
    return learned.center + learned.scale * out


def _make_field(
    model: Model,
    count: int,
    random: np.random.Generator,
    origin: NDArray,
):
    """Return a random field made of waves, readable anywhere.

    Its correlation is exponential, as in the kriging.
    """
    wave = random.standard_normal((_WAVES, 3))
    wave /= np.abs(random.standard_normal((_WAVES, 1))) + 1e-9
    wave /= model.reach
    weight = random.standard_normal((2 * _WAVES, count))
    weight *= np.sqrt((1 - model.nugget) / _WAVES)
    # Single precision is 10 times faster. The places start from the
    # boreholes, because it is too rough for coordinates such as UTM.
    start = np.remainder(origin @ wave.T, 2 * np.pi)
    start, wave = start.astype(np.float32), wave.astype(np.float32)
    cosine, sine = np.split(weight.astype(np.float32), 2)

    def read(place: NDArray) -> NDArray:
        near = (place - origin).astype(np.float32)
        out = np.empty((len(near), count))
        for k in range(0, len(near), _IN_CACHE):
            part = slice(k, k + _IN_CACHE)
            angle = near[part] @ wave.T + start
            out[part] = np.cos(angle) @ cosine + np.sin(angle) @ sine
        return out

    return read
