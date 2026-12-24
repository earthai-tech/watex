"""The factor of a matrix that only ties neighbors."""

import numpy as np
import pytest
from scipy.sparse import csr_array

from watex.inversion import solve_smooth
from watex.inversion._band import BandFactor


def smoothing(rows, columns):
    """Return the matrix of a grid of blocks, in a mixed order."""
    place = np.random.default_rng(3).permutation(rows * columns)
    place = place.reshape(rows, columns)
    links = []
    for a, b in (
        (place[:-1], place[1:]),
        (place[:, :-1], place[:, 1:]),
    ):
        for i, j in zip(a.ravel(), b.ravel(), strict=True):
            link = np.zeros(rows * columns)
            link[i], link[j] = 1, -1
            links.append(link)
    links = np.array(links)
    return links.T @ links + 1e-3 * np.eye(rows * columns)


@pytest.mark.parametrize("shape", [(1, 2), (4, 5), (9, 60)])
def test_solves_as_a_full_matrix(shape):
    full = smoothing(*shape)
    factor = BandFactor(csr_array(full))
    values = np.random.default_rng(0).normal(size=(len(full), 3))
    for right in (values, values[:, 0]):
        found = factor.solve_upper(factor.solve_lower(right))
        np.testing.assert_allclose(
            found, np.linalg.solve(full, right), rtol=1e-8
        )


@pytest.mark.parametrize("count", [1, 2, 40])
def test_smooth_solution_is_that_of_the_full_factor(count):
    full = smoothing(6, 20)
    draw = np.random.default_rng(1)
    change = draw.normal(size=(count, len(full)))
    data = change @ np.ones(len(full)) + draw.normal(size=count)
    lower = np.linalg.cholesky(full)
    one, amount = solve_smooth(change, data, lower, least=0.1)
    two, same = solve_smooth(
        change, data, BandFactor(csr_array(full)), least=0.1
    )
    assert same == pytest.approx(amount)
    np.testing.assert_allclose(two, one, rtol=1e-6, atol=1e-9)
    # It is the solution of the usual equations.
    np.testing.assert_allclose(
        change.T @ (change @ one) + amount * full @ one,
        change.T @ data,
        rtol=1e-6,
        atol=1e-8,
    )
