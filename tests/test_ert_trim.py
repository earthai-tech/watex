"""Leave out the measurements that no ground explains."""

import numpy as np
import pytest

import watex as wx
from watex.exceptions import (
    NotFittedError,
    SurveyError,
    ValidationError,
)
from watex.survey import SpectralSurvey

BAD = [20, 60, 130]


@pytest.fixture(scope="module")
def ground():
    """A clay in a resistive ground, with polarized ore under it."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=30)
    mesh = wx.Mesh2D.from_survey(plan)
    rho, m = mesh.fill(300), mesh.fill(5)
    clay = mesh.box(x=(60, 95), depth=(6, 16))
    rho[clay], m[clay] = 30, 40
    return plan, wx.Ground2D(mesh, rho, chargeability=m)


@pytest.fixture(scope="module")
def table(ground):
    plan, earth = ground
    out = earth.simulate(plan, random_state=0).to_frame()
    out.loc[BAD, "resistance"] *= [3, 0.4, 2.5]
    return out[["a", "b", "m", "n", "resistance", "chargeability"]]


@pytest.fixture(scope="module")
def usual(table):
    return wx.ERT().fit(table)


def test_finds_the_wrong_values(usual, table):
    clean = usual.trim()
    left = clean.left_out_
    assert set(BAD) <= set(left.index)
    # A few good values are just over the limit.
    assert len(left) <= 6
    assert clean.n_data_ == usual.n_data_ - len(left) < len(table)
    # Too large, too small, too large.
    side = np.sign(left.loc[BAD, "difference"])
    assert side.tolist() == [1, -1, 1]
    np.testing.assert_allclose(
        left.loc[BAD, "resistance"], table.loc[BAD, "resistance"]
    )
    plain = [
        np.sqrt((m.differences_**2).mean()) for m in (usual, clean)
    ]
    assert plain[1] < 0.25 * plain[0]
    assert "measurements left out" in clean.fit_log_[-1]
    assert not hasattr(usual, "left_out_")


def test_keeps_a_good_line(ground):
    plan, earth = ground
    model = wx.ERT().fit(earth.simulate(plan, random_state=1))
    assert len(model.trim().left_out_) < 0.02 * model.n_data_
    clean = model.trim(80)
    assert clean.left_out_.empty
    assert "difference" in clean.left_out_
    assert "0 of" in clean.fit_log_[-1]


def test_neighbors_that_agree(table):
    # Two neighbors that are both too large can be the ground.
    survey = wx.read_ert(table)
    place = survey.pseudo_position()
    near = np.hypot(
        place["x"] - place["x"].iloc[200],
        place["depth"] - place["depth"].iloc[200],
    )
    pair = near.argsort()[:2].tolist()
    both = table.copy()
    both.loc[pair, "resistance"] *= 3
    model = wx.ERT().fit(both)
    assert not set(pair) & set(model.trim(rounds=1).left_out_.index)
    every = model.trim(keep_neighbors=False, rounds=1)
    assert set(pair) <= set(every.left_out_.index)


def test_same_class_and_limit(table):
    model = wx.IP().fit(table)
    clean = model.trim(60)
    assert isinstance(clean, wx.IP)
    assert "chargeability" in clean.section_
    assert set(clean.left_out_.index) <= set(BAD)


def test_refuses(usual):
    with pytest.raises(SurveyError, match="More than 30%"):
        usual.trim(0.1, keep_neighbors=False)
    with pytest.raises(ValidationError):
        usual.trim(-5)
    with pytest.raises(NotFittedError):
        wx.ERT().trim()
    with pytest.raises(ValidationError, match="trim"):
        wx.SSIP()._source()


def test_weak_signal(table):
    field = table.assign(voltage=5.0, current=200.0)
    field.loc[[3, 4], "voltage"] = [0.1, -0.2]
    field.loc[7, "current"] = 10.0
    work = wx.DataProcessor().fit(field)
    assert work.apply("weak_signal").n_rejected_ == 2
    work = wx.DataProcessor().fit(field)
    both = work.apply("weak_signal", voltage=0.15, current=50)
    assert both.n_rejected_ == 2
    assert "2 value(s)" in both.history_["note"].iloc[-1]
    with pytest.raises(ValidationError):
        wx.DataProcessor().fit(table).apply("weak_signal")


def test_spectral_line():
    plan = wx.make_survey("dipole_dipole", n_electrodes=20)
    mesh = wx.Mesh2D.from_survey(plan)
    earth = wx.Ground2D(mesh, 100, chargeability=50)
    parts = {}
    for frequency in (0.1, 1.0, 10.0):
        one = earth.simulate(plan, random_state=0).to_frame()
        one["phase"] = -10.0
        one.loc[7, "resistance"] *= 3
        columns = ["a", "b", "m", "n", "resistance", "phase"]
        parts[frequency] = wx.read_ert(one[columns])
    model = wx.SIP().fit(SpectralSurvey(parts))
    clean = model.trim(12, rounds=1)
    assert type(clean) is type(model)
    assert 7 in clean.left_out_.index
    assert clean.n_data_ == model.n_data_ - len(clean.left_out_)


def test_draws_an_error_that_a_step_gave(table):
    work = wx.DataProcessor().fit(table)
    work = work.apply("error_model", percent=2, floor=0.001)
    axes = work.plot("error")
    assert "no such values" in axes[0].get_title(loc="left")
    assert axes[0].get_xlim() == axes[1].get_xlim()
