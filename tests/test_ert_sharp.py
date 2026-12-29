"""Sharp style, automatic error, and hidden measurements."""

import numpy as np
import pytest

import watex as wx
from watex.exceptions import SurveyError, ValidationError
from watex.inversion import Tuning


def make_line(rock, noise=0.01):
    """Laterite and a weathered layer, over a rock at 16 m."""
    plan = wx.make_survey(
        "schlumberger", n_electrodes=30, separations=range(1, 10)
    )
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(rock)
    rho[mesh.box(depth=(0, 16))] = 150
    rho[mesh.box(depth=(0, 4))] = 1500
    return wx.Ground2D(mesh, rho).simulate(
        plan, noise=noise, random_state=0
    )


def rock_of(ert):
    table = ert.section_
    part = table["x"].between(45, 100)
    part &= table["depth"].between(19, 24)
    return table[part]["resistivity"].median()


@pytest.fixture(scope="module")
def line():
    return make_line(4000)


@pytest.fixture(scope="module")
def usual(line):
    return wx.ERT().fit(line)


@pytest.fixture(scope="module")
def sharp(line):
    return wx.ERT(style="sharp", error="auto").fit(line)


def test_a_strong_rock_comes_out_stronger(usual, sharp):
    assert rock_of(sharp) > 1.5 * rock_of(usual)
    assert rock_of(sharp) < 12000


def test_no_strong_rock_is_invented():
    ert = wx.ERT(style="sharp", error="auto").fit(make_line(400))
    assert rock_of(ert) < 800


def test_the_error_is_found(sharp, usual):
    assert sharp.error_ == pytest.approx(1, abs=0.4)
    assert usual.error_ == pytest.approx(3)


def test_noise_is_not_taken_for_ground():
    ert = wx.ERT(error="auto").fit(make_line(4000, noise=0.05))
    assert ert.error_ == pytest.approx(5, abs=1.5)


def test_a_large_error_is_told(line, usual):
    ert = wx.ERT(error=0.06).fit(line)
    assert any("error='auto'" in text for text in ert.fit_log_)
    assert not any("error='auto'" in text for text in usual.fit_log_)


def test_hidden_measurements(usual, sharp):
    seen = usual.hide_measurements(0.2)
    again = usual.hide_measurements(0.2)
    np.testing.assert_array_equal(seen, again)
    assert len(seen) == round(0.2 * usual.n_data_)
    better = sharp.hide_measurements(0.2)
    np.testing.assert_allclose(seen["measured"], better["measured"])
    assert better["difference"].median() < seen["difference"].median()
    with pytest.raises(SurveyError, match="hidden"):
        usual.hide_measurements(0.001)


def test_ip_takes_the_new_options():
    plan = wx.make_survey(
        "dipole_dipole", n_electrodes=16, separations=range(1, 5)
    )
    mesh = wx.Mesh2D.from_survey(plan)
    rho, ip = mesh.fill(300), mesh.fill(5.0)
    ip[mesh.box(x=(30, 45), depth=(3, 9))] = 60
    line = wx.Ground2D(mesh, rho, chargeability=ip).simulate(
        plan, random_state=0
    )
    model = wx.IP(style="sharp", error="auto").fit(line)
    assert model.section_["chargeability"].max() > 20
    assert len(model.hide_measurements()) >= 5


@pytest.mark.parametrize(
    "wrong",
    [
        {"cooling": 1},
        {"sharpness": 1.5},
        {"sharpness": "very"},
        {"edge": 0},
    ],
)
def test_wrong_settings(wrong):
    with pytest.raises(ValidationError):
        wx.SectionSettings(**wrong)


def test_sharpness_sets_the_last_stage():
    assert Tuning().stages == []
    assert Tuning(sharpness=1.0).stages[-1] == (0.0, 0.1)
    assert Tuning(sharpness=0.0).stages[-1][0] == 1


def test_settings_reach_the_inversion(line, sharp):
    soft = wx.ERT(
        style="sharp",
        error="auto",
        settings={"sharpness": 0, "cooling": 3},
    ).fit(line)
    assert rock_of(soft) != pytest.approx(rock_of(sharp), rel=1e-3)
    with pytest.raises(ValidationError):
        wx.ERT(error="best").fit(line)
