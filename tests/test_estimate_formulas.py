"""The equations of the theory pages, written again without the code.

Pages ``theory/quarry.rst`` and ``theory/ore_grade.rst``.
"""

import numpy as np
from scipy.spatial.distance import cdist

from watex.interpretation._grades import draw, learn
from watex.interpretation._rock_top import (
    Holes,
    Reading,
    covariance,
    draw_tops,
    guess,
    is_strange,
)
from watex.interpretation._rule import RULE


def test_the_surfaces_of_a_quarry():
    random = np.random.default_rng(0)
    place = random.uniform(0, 100, (40, 2))
    clues = random.uniform(RULE.low, RULE.high, (40, 8))
    clues[:3, 4] = 9
    reading = Reading(np.full(40, 2.0), clues, np.full(40, 0.2))
    middle = 2 + np.clip(clues, RULE.low, RULE.high) @ RULE.weights
    assert np.allclose(guess(reading, RULE), middle)
    unlike = is_strange(reading, RULE)
    assert unlike == 3 / 40
    reach = 1.6 * 141 / (1 + 10 * unlike)
    away = cdist(place, place)
    local = 0.13 * (1 + 10 * 0.2**2)
    spread = 0.06 + local * np.exp(-away / reach)
    found = covariance(place, reading, RULE, 141)
    assert np.allclose(found, spread)
    at = np.array([3, 17, 30])
    gap = np.array([0.5, 0.1, -0.2])
    top = np.exp(middle[at] + gap)
    tops = draw_tops(
        *(middle, spread, Holes(at, top, np.full(3, np.nan))),
        *(20000, random),
    )
    known = spread[np.ix_(at, at)] + 0.05**2 * np.eye(3)
    weights = spread[:, at] @ np.linalg.inv(known)
    misfit = gap @ np.linalg.solve(known, gap)
    left = np.diag(spread - weights @ spread[at])
    # The mean of (8 + Q) over a chi-square of 8 + 3.
    left = left * (8 + misfit) / (8 + 3 - 2)
    tops = np.log(tops)
    expected = middle + weights @ gap
    assert np.allclose(tops.mean(axis=0), expected, atol=0.02)
    assert np.allclose(tops.std(axis=0), np.sqrt(left), rtol=0.05)


def test_the_grades_of_an_ore():
    random = np.random.default_rng(1)
    place = random.uniform(0, 100, (30, 3))
    lines = random.normal(size=(30, 2))
    score = -2 + lines[:, 0] + random.normal(0, 0.5, 30)
    cells = random.uniform(0, 100, (12, 3))
    there = random.normal(size=(12, 2))
    poor = np.log(0.03)
    learned = learn(place, score, lines, poor)
    middle, scale = score.mean(), max(score.std(), 0.8)
    y = (score - middle) / scale
    trend = np.column_stack([np.ones(30), lines])
    wanted = np.column_stack([np.ones(12), there])
    first = np.array([poor - middle, 1, 0]) / scale
    prior = np.eye(3) * (scale / 0.5) ** 2
    size = np.linalg.norm(np.ptp(place, axis=0))
    scores, means, squares = [], [], []
    for reach in np.array([0.04, 0.08, 0.15, 0.3, 0.6]) * size:
        for nugget in (0.05, 0.2, 0.45):
            link = (1 - nugget) * np.exp(-cdist(place, place) / reach)
            link += nugget * np.eye(30)
            inverse = np.linalg.inv(link)
            inner = 0.3 * trend.T @ inverse @ trend + prior
            goal = 0.3 * trend.T @ inverse @ y + prior @ first
            slope = np.linalg.solve(inner, goal)
            rest, move = y - trend @ slope, slope - first
            free = 4 + 0.05 * 30
            variance = 4 + 0.05 * rest @ inverse @ rest
            variance = (variance + move @ prior @ move) / free
            scores.append(
                -0.05 / 2 * np.linalg.slogdet(link)[1]
                - np.linalg.slogdet(inner)[1] / 2
                - free / 2 * np.log(variance)
            )
            toward = (1 - nugget) * np.exp(
                -cdist(cells, place) / reach
            )
            weights = toward @ inverse
            mean = wanted @ slope + weights @ rest
            lack = wanted - weights @ trend
            left = 1 - nugget - (weights * toward).sum(axis=1)
            left += np.diag(lack @ np.linalg.inv(inner) @ lack.T)
            means.append(mean)
            squares.append(
                variance * free / (free - 2) * left + mean**2
            )
    chance = np.exp(np.array(scores) - max(scores))
    chance /= chance.sum()
    assert np.allclose([m.chance for m in learned.models], chance)
    mean = chance @ np.array(means)
    spread = np.sqrt(chance @ np.array(squares) - mean**2)
    found = draw(learned, cells, there, 20000, random)
    found = (found - middle) / scale
    assert np.allclose(found.mean(axis=0), mean, atol=0.04)
    assert np.allclose(found.std(axis=0), spread, rtol=0.08)
