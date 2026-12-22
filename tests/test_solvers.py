import copy
import importlib.util
import pickle

import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import DependencyError, ValidationError
from watex.forward import make_solver

# These packages are optional. A job of GitHub installs them.
OTHERS = [
    pytest.param(
        name,
        marks=pytest.mark.skipif(
            importlib.util.find_spec(name) is None,
            reason=f"{name} is not installed",
        ),
    )
    for name in ("pygimli", "simpeg")
]


def make_line(hill=False, array="dipole_dipole"):
    plan = wx.make_survey(
        array, n_electrodes=16, spacing=5, separations=range(1, 5)
    )
    if hill:
        x = plan.electrodes["x"]
        plan = wx.ElectricalSurvey(
            plan.to_frame(),
            topography=pd.DataFrame(
                {"x": x, "elevation": 10 * np.sin(x / 25)}
            ),
        )
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(500.0)
    rho[mesh.box(depth=(0, 5))] = 60
    rho[mesh.box(x=(30, 45), depth=(5, 60))] = 100
    return plan, mesh, rho


@pytest.mark.parametrize("name", OTHERS)
@pytest.mark.parametrize(
    ("hill", "array"),
    [
        (False, "dipole_dipole"),
        (True, "dipole_dipole"),
        (False, "pole_dipole"),
        (True, "wenner"),
    ],
)
def test_the_solvers_agree(name, hill, array):
    plan, mesh, rho = make_line(hill, array)
    ours = make_solver("watex", mesh, plan)
    other = make_solver(name, mesh, plan)
    # Each has its own error on this mesh, up to 1% where the ground
    # changes suddenly. With finer cells they become equal.
    apart = np.log(other.response(rho) / ours.response(rho))
    assert np.sqrt(np.mean(apart**2)) < 0.005
    assert np.abs(apart).max() < 0.02
    np.testing.assert_allclose(
        other.geometric_factor, ours.geometric_factor, rtol=0.03
    )
    place = mesh.centers
    blocks = 4 * np.digitize(place["depth"], [3, 8]) + np.digitize(
        place["x"], [20, 37, 55]
    )
    rng = np.random.default_rng(0)
    value = np.exp(rng.normal(5, 0.7, 12))[blocks]
    response, change = other.sensitivity(value, blocks)
    exact, slope = ours.sensitivity(value, blocks)
    np.testing.assert_allclose(response, exact, rtol=0.02)
    np.testing.assert_allclose(change, slope, atol=0.05)
    np.testing.assert_allclose(change.sum(axis=1), 1, atol=2e-3)


@pytest.mark.parametrize("name", OTHERS)
def test_values_that_change_inside_a_block(name):
    plan, mesh, rho = make_line()
    blocks = (mesh.centers["depth"] > 7).to_numpy().astype(int)
    other = make_solver(name, mesh, plan)
    _, change = other.sensitivity(rho, blocks)
    _, slope = make_solver("watex", mesh, plan).sensitivity(
        rho, blocks
    )
    np.testing.assert_allclose(change, slope, atol=0.03)


@pytest.mark.parametrize("name", OTHERS)
def test_a_copy_still_works(name):
    plan, mesh, rho = make_line()
    solver = make_solver(name, mesh, plan)
    expected = solver.response(rho)
    for same in (
        copy.deepcopy(solver),
        pickle.loads(pickle.dumps(solver)),
    ):
        np.testing.assert_allclose(same.response(rho), expected)


@pytest.mark.parametrize("name", OTHERS)
def test_the_same_section(name):
    plan, mesh, rho = make_line(hill=True)
    ground = wx.Ground2D(mesh, rho, chargeability=30)
    line = ground.simulate(plan, random_state=0)
    usual = wx.IP().fit(line)
    other = wx.IP(solver=name).fit(line)
    assert other.misfit_ == pytest.approx(usual.misfit_, abs=0.3)
    seen = usual.section_["coverage"] > 0.05
    ratio = (
        other.section_["resistivity"] / usual.section_["resistivity"]
    )
    assert np.abs(np.log(ratio[seen])).median() < 0.05
    ip = other.section_["chargeability"][seen]
    assert ip.median() == pytest.approx(30, abs=3)
    pickle.loads(pickle.dumps(other))


@pytest.mark.parametrize("name", OTHERS)
def test_ground_with_another_solver(name):
    plan, mesh, rho = make_line()
    ground = wx.Ground2D(mesh, rho)
    np.testing.assert_allclose(
        ground.response(plan, solver=name),
        ground.response(plan),
        rtol=0.01,
    )


def test_only_our_solver_has_a_phase():
    plan, mesh, rho = make_line()
    ground = wx.Ground2D(mesh, rho, phase=-10)
    with pytest.raises(ValidationError, match="phase"):
        ground.response(plan, solver="pygimli")


def test_unknown_solver():
    plan, mesh, rho = make_line()
    with pytest.raises(ValidationError, match="solver"):
        make_solver("res2dinv", mesh, plan)
    line = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)
    with pytest.raises(ValidationError, match="solver"):
        wx.ERT(solver="res2dinv").fit(line)


@pytest.mark.parametrize("name", ["pygimli", "simpeg"])
def test_missing_package(name, monkeypatch):
    plan, mesh, _ = make_line()
    # None makes Python answer that the package is not there.
    monkeypatch.setitem(__import__("sys").modules, name, None)
    with pytest.raises(DependencyError, match=rf"watex\[{name}\]"):
        make_solver(name, mesh, plan)


@pytest.mark.parametrize("method", [wx.ERT, wx.IP, wx.SIP, wx.SSIP])
def test_every_section_method_has_the_choice(method):
    assert method().get_params()["solver"] == "watex"
    assert method(solver="simpeg").solver == "simpeg"
