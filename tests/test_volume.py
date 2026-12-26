"""One inversion for many lines."""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import (
    ConvergenceWarning,
    SurveyError,
    ValidationError,
)
from watex.forward import VolumeSolver
from watex.interpretation._volume import _flat_factor
from watex.mesh import Mesh3D
from watex.survey import ElectricalSurvey

UNIT = 5.0
LONG = 14
GAPS = np.arange(5) * 10.0


@pytest.fixture(scope="module")
def site():
    """Five lines over a conductive body on one side of the site."""
    plan = wx.make_survey(
        "dipole_dipole", n_electrodes=LONG, spacing=UNIT
    )
    x = plan.electrodes["x"].to_numpy()
    place = np.array([(a, b) for b in GAPS for a in x])
    group = np.repeat(range(len(GAPS)), LONG)
    one = plan.data[list("abmn")].to_numpy()
    abmn = np.vstack([one + LONG * i for i in range(len(GAPS))])
    mesh = Mesh3D.from_places(place, (2.5, 5.0), 20)
    return plan, place, group, abmn, mesh


@pytest.fixture(scope="module")
def solver(site):
    _, place, group, abmn, mesh = site
    return VolumeSolver(mesh, place, group, abmn)


def test_uniform_ground(site, solver):
    _, place, _, abmn, mesh = site
    exact = 1 / _flat_factor(place, abmn)
    # The mesh is coarse near the electrodes. This error cancels in
    # the inversion.
    error = np.abs(solver.uniform / exact - 1)
    assert np.median(error) < 0.03 and error.max() < 0.25
    ten = solver.measure(np.full(mesh.n_cells, 10.0))
    assert np.allclose(ten / solver.uniform, 10, rtol=1e-3)


def test_layers_agree_with_the_exact_answer(site, solver):
    _, place, _, abmn, mesh = site
    top = mesh.depth[np.searchsorted(mesh.depth, 5)]
    rho = np.where(mesh.centers[:, 2] < top, 100.0, 600.0)
    part = 500 / 700
    n = np.arange(1, 300)[:, None]

    def potential(one, two):
        away = place[abmn[:, one]] - place[abmn[:, two]]
        r = np.linalg.norm(away, axis=1)
        image = part**n / np.sqrt(r**2 + (2 * n * top) ** 2)
        return 100 / (2 * np.pi) * (1 / r + 2 * image.sum(axis=0))

    voltage = potential(0, 2) - potential(0, 3)
    voltage -= potential(1, 2) - potential(1, 3)
    exact = voltage * _flat_factor(place, abmn)
    found = solver.measure(rho) / solver.uniform
    assert np.abs(found / exact - 1).max() < 0.015


def test_derivatives(site, solver):
    mesh = site[-1]
    along, _, depth = mesh.centers.T
    rho = np.where(depth < 4, 80.0, 300.0)
    blocks = np.where(along < 30, 0, 1) + 2 * (depth > 6)
    voltage, change = solver.sensitivity(rho, blocks, 4)
    assert np.allclose(change.sum(axis=1), 1, atol=2e-3)
    more, less = (
        np.log(solver.measure(np.where(blocks == 2, part * rho, rho)))
        for part in (1.1, 1 / 1.1)
    )
    moved = (more - less) / (2 * np.log(1.1))
    assert np.allclose(moved, change[:, 2], atol=4e-3)


def make_lines(site, solver, hills=0.0, noise=0.01):
    """Measure a body that only the last lines are over."""
    plan, _, _, abmn, mesh = site
    along, across, depth = mesh.centers.T
    body = (
        (np.abs(along - 32) < 13)
        & (across > 22)
        & (depth > 3)
        & (depth < 12)
    )
    rho = np.where(body, 20.0, 200.0)
    if hills:
        u, v = np.meshgrid(mesh.along, mesh.across, indexing="ij")
        ground = hills * np.sin(np.clip(u, 0, 65) / 20)
        mesh = mesh.with_elevation(ground + 0 * v)
        solver = VolumeSolver(mesh, site[1], site[2], abmn)
    voltage = solver.measure(rho).reshape(len(GAPS), -1)
    rng = np.random.default_rng(0)
    voltage *= 1 + noise * rng.standard_normal(voltage.shape)
    x = plan.electrodes["x"].to_numpy()
    topography = None
    if hills:
        topography = pd.DataFrame(
            {"x": x, "elevation": hills * np.sin(x / 20)}
        )
    lines = {}
    for i, gap in enumerate(GAPS):
        table = pd.DataFrame(
            x[plan.data[list("abmn")].to_numpy()], columns=list("abmn")
        )
        table["resistance"] = voltage[i]
        # The lines go to the north-east on the map.
        start = np.array([1000.0, 5000.0]) + gap * np.array(
            [-0.8, 0.6]
        )
        end = start + 65 * np.array([0.6, 0.8])
        lines[f"L{i}"] = (
            ElectricalSurvey(table, topography),
            [start, end],
        )
    return lines


def at(block, along, across):
    place = np.array([1000.0, 5000.0])
    place = place + along * np.array([0.6, 0.8])
    place = place + across * np.array([-0.8, 0.6])
    rows = block.at(*place).set_index("depth")["resistivity"]
    return float(np.interp(7, rows.index, rows))


@pytest.mark.parametrize("style", ["smooth", "blocky"])
def test_body_is_found_at_its_place(site, solver, style):
    model = wx.ERT3D(style=style).fit(make_lines(site, solver))
    assert model.misfit_ < 4
    assert at(model.block_, 32, 34) < 60
    assert at(model.block_, 32, 5) > 130
    assert model.n_lines_ == 5
    assert model.lines_["n_data"].sum() == len(model.data_)
    assert isinstance(model.block_, wx.GroundBlock)


def test_hills_do_not_change_the_ground(site, solver):
    lines = make_lines(site, solver, hills=4)
    model = wx.ERT3D().fit(lines)
    assert model.misfit_ < 4
    assert np.ptp(model.block_.elevation) > 2
    assert at(model.block_, 32, 34) < 60
    assert at(model.block_, 32, 5) > 130


def test_bad_line_is_named(site, solver):
    lines = make_lines(site, solver)
    survey, path = lines["L1"]
    rng = np.random.default_rng(3)
    wrong = survey.data["resistivity"] * rng.uniform(
        0.3, 3, len(survey)
    )
    lines["L1"] = survey.with_data(resistivity=wrong), path
    model = wx.ERT3D().fit(lines)
    assert model.lines_["doubtful"].idxmax() == "L1"
    assert any("'L1'" in text for text in model.fit_log_)


def test_lines_far_apart_are_reported(site, solver):
    lines = {
        name: (
            survey,
            np.array(path) * [1, 1] + i * np.array([-24, 18]),
        )
        for i, (name, (survey, path)) in enumerate(
            make_lines(site, solver).items()
        )
    }
    model = wx.ERT3D(max_iter=6).fit(lines)
    assert any("unknown" in text for text in model.fit_log_)


def test_wrong_input(site, solver):
    lines = make_lines(site, solver)
    with pytest.raises(SurveyError, match="two lines"):
        wx.ERT3D().fit({"L0": lines["L0"]})
    with pytest.raises(ValidationError, match="a survey or a file"):
        wx.ERT3D().fit({**lines, "L9": (3, [(0, 0), (1, 1)])})
    with pytest.raises(ValidationError, match="both ends"):
        wx.ERT3D().fit({**lines, "L9": (lines["L0"][0], [(0, 0)])})
    with pytest.raises(SurveyError, match="no measurements"):
        wx.ERT3D().fit({**lines, "L9": (site[0], [(0, 0), (1, 1)])})


def test_many_lines_are_drawn(site, solver):
    model = wx.ERT3D(max_iter=2)
    with pytest.warns(wx.exceptions.ConvergenceWarning):
        model.fit(make_lines(site, solver))
    ax = model.plot()
    assert len(ax.figure.axes) == 2
    assert any(t.get_text() == "N" for t in ax.texts)


def test_noisy_field_lines_are_still_explained(site, solver):
    """Stones and bad contacts must not stop the inversion early."""
    mesh = site[-1]
    rng = np.random.default_rng(1)

    class Stony:
        def measure(self, rho):
            stones = np.exp(2.5 * rng.standard_normal(len(rho)))
            top = mesh.centers[:, 2] < 3
            return solver.measure(np.where(top, rho * stones / 8, rho))

    lines = make_lines(site, Stony(), noise=0.25)
    model = wx.ERT3D().fit(lines)
    # The fast search alone stops at 55 %.
    assert model.misfit_ < 40
    assert at(model.block_, 32, 34) < 60
    assert at(model.block_, 32, 5) > 130


def test_ground_far_from_the_lines_is_pale(site, solver):
    lines = make_lines(site, solver)
    # Two lines on one side and one far away: a gap in the middle.
    some = {name: lines[name] for name in ("L0", "L1", "L4")}
    survey, path = some["L4"]
    some["L4"] = survey, np.array(path) + np.array([-32, 24])
    block = wx.ERT3D(max_iter=5).fit(some).block_
    assert block.reach == 4 * UNIT

    def pale(ax):
        paint = ax.collections[0].get_facecolor()
        plt.close(ax.figure)
        return (paint[:, :3].min(axis=1) > 0.6).mean()

    def seen():
        scene = wx.View3D(block)._scene("slices", None, (5,))[0]
        return (scene.panels[0].image[..., 3] > 0).mean()

    drawn, shown = pale(block.plot()), seen()
    block.reach = None
    assert drawn > pale(block.plot()) + 0.1
    assert shown < 0.9 * seen()


def make_ip_lines(site, solver, body=60.0, kind="chargeability"):
    """Add a polarized body, at the place of the conductive one."""
    along, across, depth = solver.mesh.centers.T
    ore = (
        (np.abs(along - 32) < 13)
        & (across > 22)
        & (depth > 3)
        & (depth < 12)
    )
    rho, m = np.where(ore, 100.0, 200.0), np.where(ore, body, 5.0)
    steady = solver.measure(rho)
    first = solver.measure(rho * (1 - m / 1000))
    apparent = 1000 * (1 - first / steady)
    rng = np.random.default_rng(1)
    apparent += 0.5 * rng.standard_normal(len(apparent))
    if kind == "phase":
        apparent = -apparent
    lines = make_lines(site, solver)
    parts = np.split(apparent, len(lines))
    steady = np.split(steady, len(lines))
    out = {}
    for (name, (survey, path)), ip, v in zip(
        lines.items(), parts, steady, strict=True
    ):
        table = survey.to_frame().drop(columns="resistivity")
        table["resistance"], table[kind] = v, ip
        out[name] = ElectricalSurvey(table), path
    return out


@pytest.mark.parametrize("kind", ["chargeability", "phase"])
def test_polarized_body_is_found_in_3d(site, solver, kind):
    model = wx.IP3D().fit(make_ip_lines(site, solver, kind=kind))
    assert model.ip_ == kind
    assert model.ip_misfit_ < 1.5
    place = np.array([1000.0, 5000.0])
    place = place + 32 * np.array([0.6, 0.8])
    found = [
        model.block_.at(*(place + gap * np.array([-0.8, 0.6])))
        .set_index("depth")[kind]
        .pipe(lambda v: float(np.interp(7, v.index, v)))
        for gap in (34, 5)
    ]
    assert 30 < found[0] < 90
    assert found[1] < 15
    assert {"ip_measured", "ip_calculated"} <= {*model.data_}
    if kind == "chargeability":
        ore = wx.TargetBodies(chargeability=(25, None)).fit(
            model.block_
        )
        assert ore.n_bodies_ == 1
        assert ore.bodies_["measured"][1] > 0.5


def test_ip_in_3d_needs_a_polarization(site, solver):
    lines = make_lines(site, solver)
    with pytest.raises(SurveyError, match="no phase"):
        wx.IP3D().fit(lines)
    polarized = make_ip_lines(site, solver)
    mixed = {**polarized, "L0": lines["L0"]}
    with pytest.raises(SurveyError, match="'L0' has no charge"):
        wx.IP3D().fit(mixed)


def test_bad_contact_is_named_before_the_inversion():
    plan = wx.make_survey("wenner", n_electrodes=16, spacing=5)
    mesh = wx.Mesh2D.from_survey(plan)
    ground = wx.Ground2D(mesh, mesh.fill(100))
    line = ground.simulate(plan, random_state=0)
    data = line.to_frame()
    bad = (data[list("abmn")] == 35).any(axis=1)
    random = np.random.default_rng(1)
    data.loc[bad, "resistance"] *= random.uniform(0.4, 2.5, bad.sum())
    wrong = wx.read_ert(data[[*"abmn", "resistance"]])
    model = wx.ERT3D(max_iter=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(
            {
                "P1": (line, [(0, 0), (75, 0)]),
                "P2": (wrong, [(0, 10), (75, 10)]),
            }
        )
    notes = [n for n in model.fit_log_ if "bad contact" in n]
    assert len(notes) == 1
    assert "'P2'" in notes[0] and " 35 m" in notes[0]
