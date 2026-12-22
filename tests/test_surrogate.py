import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import (
    NotFittedError,
    ValidationError,
    WatexWarning,
)
from watex.forward import LayeredEarth

AB2 = np.geomspace(2, 150, 14)
LIMITS = {"top": (20, 300), "rock": (300, 5000), "thickness": (3, 40)}


def sounding(top, rock, thickness):
    return LayeredEarth([top, rock], [thickness]).response(AB2)


@pytest.fixture(scope="module")
def fast():
    return wx.Surrogate(LIMITS, n_simulations=120, random_state=0).fit(
        sounding
    )


def test_the_error_is_honest(fast):
    rng = np.random.default_rng(1)
    cases = pd.DataFrame(
        {
            name: np.exp(rng.uniform(*np.log(ends), 60))
            for name, ends in LIMITS.items()
        }
    )
    exact = [sounding(**c) for c in cases.to_dict("records")]
    left = np.log(fast.predict(cases) / exact)
    assert np.sqrt(np.mean(left**2)) < 2 * fast.error_
    assert fast.error_ < 0.02
    assert fast.results_.shape == (120, 14)
    assert list(fast.simulations_) == list(LIMITS)


def test_one_case_or_many(fast):
    case = {"top": 100, "rock": 1000, "thickness": 10}
    one = fast.predict(case)
    assert one.shape == (14,)
    many = fast.predict(pd.DataFrame([case, case]))
    np.testing.assert_allclose(many, [one, one])
    with pytest.warns(WatexWarning, match="outside"):
        fast.predict({**case, "top": 1000})
    with pytest.raises(ValidationError, match="Missing"):
        fast.predict({"top": 100})


def test_match_agrees_with_the_exact_answer(fast):
    truth = {"top": 80, "rock": 1500, "thickness": 12}
    noise = np.random.default_rng(0).normal(0, 0.03, 14)
    data = sounding(**truth) * np.exp(noise)
    found = fast.match(data, error=0.03)
    assert 0.5 < found.attrs["misfit"] < 1.3
    assert found.attrs["copy_error"] < 0.3
    assert list(found.columns) == ["low", "median", "high"]

    # A fine grid around the truth gives the exact answer.
    axes = [
        np.linspace(np.log(value) - wide, np.log(value) + wide, 25)
        for value, wide in zip(
            truth.values(), (0.12, 0.7, 0.25), strict=True
        )
    ]
    grid = np.array(np.meshgrid(*axes, indexing="ij")).reshape(3, -1)
    response = [sounding(*point) for point in np.exp(grid).T]
    left = np.log(np.array(response) / data) / 0.03
    size = -0.5 * (left**2).sum(axis=1)
    weight = np.exp(size - size.max())
    weight /= weight.sum()
    mean = grid @ weight
    spread = np.sqrt((grid - mean[:, None]) ** 2 @ weight)

    samples = np.log(found.attrs["samples"]).to_numpy()
    assert (np.abs(samples.mean(axis=0) - mean) < 0.2 * spread).all()
    np.testing.assert_allclose(samples.std(axis=0), spread, rtol=0.15)


def test_results_with_a_sign():
    """Results that can be negative keep their unit."""

    def wave(shift, size):
        return size * np.sin(np.linspace(0, 6, 20) + shift)

    copy = wx.Surrogate(
        {"shift": (-1, 1), "size": (1, 5)},
        n_simulations=60,
        random_state=0,
    ).fit(wave)
    np.testing.assert_allclose(
        copy.predict({"shift": 0.3, "size": 2}),
        wave(0.3, 2),
        atol=0.05,
    )
    found = copy.match(wave(0.3, 2), error=0.1, max_rounds=1)
    assert found.loc["shift", "median"] == pytest.approx(0.3, abs=0.05)
    assert found.loc["size", "median"] == pytest.approx(2, abs=0.1)


def test_a_wrong_simulator_is_noticed(fast):
    with pytest.warns(WatexWarning, match="errors away"):
        fast.match(np.geomspace(1000, 1, 14), max_rounds=1)


def test_wrong_input(fast):
    with pytest.raises(NotFittedError, match="not learned"):
        wx.Surrogate(LIMITS).predict({"top": 1})
    for limits in ({}, {"top": (3, 1)}, {"top": 3}):
        with pytest.raises(ValidationError, match="limits"):
            wx.Surrogate(limits).fit(sounding)
    with pytest.raises(ValidationError, match="at least 30"):
        wx.Surrogate(LIMITS, n_simulations=10).fit(sounding)
    small = wx.Surrogate({"a": (0, 1)}, n_simulations=10)
    with pytest.raises(ValidationError, match="missing or infinite"):
        small.fit(lambda a: [a, np.nan])
    sizes = iter(range(1, 100))
    with pytest.raises(ValidationError, match="same number"):
        small.fit(lambda a: np.ones(next(sizes)))
    with pytest.raises(ValidationError, match="14 values"):
        fast.match([1, 2])
    with pytest.raises(ValidationError, match="positive"):
        fast.match(np.full(14, -1.0))
    with pytest.raises(ValidationError, match="more than 0"):
        fast.match(np.ones(14), error=0)
