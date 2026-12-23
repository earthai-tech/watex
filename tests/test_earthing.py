"""The resistance of earth rods, against known formulas."""

import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import ValidationError
from watex.forward import LayeredEarth


def dwight(rho, length, diameter=0.016):
    logarithm = np.log(8 * length / diameter) - 1
    return rho / (2 * np.pi * length) * logarithm


@pytest.mark.parametrize("length", [1.5, 6, 30])
def test_uniform_ground(length):
    found = wx.earth_resistance(LayeredEarth([100]), length)
    assert found == pytest.approx(dwight(100, length), rel=0.02)


def test_equal_layers_are_one_ground():
    one = wx.earth_resistance(LayeredEarth([80]), 4)
    split = LayeredEarth([80, 80, 80], [1, 4])
    assert wx.earth_resistance(split, 4) == pytest.approx(
        one, rel=0.01
    )


def test_deep_clay_and_deep_rock():
    clay = LayeredEarth([1000, 50], [4])
    assert wx.earth_resistance(clay, 8) < (
        wx.earth_resistance(clay, 4) / 4
    )
    rock = LayeredEarth([30, 5000], [6])
    short, long = (wx.earth_resistance(rock, n) for n in (6, 12))
    assert long == pytest.approx(short, rel=0.1)


def test_two_rods_share_the_ground():
    ground, length, apart = LayeredEarth([100]), 3, 6
    one = wx.earth_resistance(ground, length)
    two = wx.earth_resistance(
        ground, length, places=[(0, 0), (apart, 0)]
    )
    ratio = 2 * length / apart
    shared = np.log(ratio + np.hypot(1, ratio)) + 1 / ratio
    shared -= np.hypot(1, 1 / ratio)
    shared *= 100 / (2 * np.pi * length)
    assert 2 * two - one == pytest.approx(shared, rel=0.03)


@pytest.mark.parametrize(
    ("length", "options"),
    [
        (0.01, {}),
        (500, {}),
        (3, {"places": [(0, 0), (0, 0)]}),
        (3, {"places": [1, 2]}),
        (3, {"places": [(0, np.nan)]}),
        (3, {"diameter": -1}),
    ],
)
def test_wrong_values(length, options):
    with pytest.raises(ValidationError):
        wx.earth_resistance(LayeredEarth([100]), length, **options)


def test_wrong_ground():
    with pytest.raises(ValidationError, match="fitted"):
        wx.earth_resistance(100, 3)


def test_wenner_is_recognized():
    a = np.array([0.5, 1, 2, 3, 5, 8, 12, 18, 25])
    ground = LayeredEarth([90, 30, 900], [1.2, 6])
    table = pd.DataFrame({"ab2": 1.5 * a, "mn2": a / 2})
    table["resistivity"] = ground.response(1.5 * a, mn2=a / 2)
    plain = wx.VerticalSounding(n_layers=3).fit(table)
    named = wx.VerticalSounding(n_layers=3, array="wenner").fit(table)
    np.testing.assert_allclose(plain.resistivity_, named.resistivity_)
