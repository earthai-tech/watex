"""Electrodes beside the line: the calculation and the files."""

import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import SurveyError, ValidationError
from watex.forward import SectionSolver
from watex.survey import ElectricalSurvey


def equatorial(aside, count=20, most=9):
    """Two parallel dipoles: B and N are beside the line."""
    rows = [
        (x, x, x + s, x + s, aside, aside)
        for s in range(1, most)
        for x in range(count - s)
    ]
    names = ["a", "b", "m", "n", "b_aside", "n_aside"]
    return ElectricalSurvey(pd.DataFrame(rows, columns=names))


def offset(aside, count=20):
    """A pole-dipole whose current is beside the line."""
    rows = [
        (x, x + n, x + n + 1, aside)
        for n in range(1, 8)
        for x in range(count - n - 1)
    ]
    names = ["a", "m", "n", "a_aside"]
    return ElectricalSurvey(pd.DataFrame(rows, columns=names))


def exact(survey, top, under, limit):
    """Apparent resistivity over two layers, with mirror images."""
    k = (under - top) / (under + top)
    order = np.arange(1, 3000)
    total = 0.0
    for sign, _, away in survey._pairs():
        far = np.hypot(away[:, None], 2 * order * limit)
        total = total + sign * (1 / away + 2 * (k**order / far).sum(1))
    return top * total * survey.geometric_factor / (2 * np.pi)


@pytest.mark.parametrize("make", [equatorial, offset])
@pytest.mark.parametrize("aside", [0.5, 1.5, 4, 8])
@pytest.mark.parametrize(("top", "under"), [(100, 10), (20, 400)])
def test_exact_solution_over_two_layers(make, aside, top, under):
    survey = make(aside)
    mesh = wx.Mesh2D.from_survey(survey, rows=[2])
    rho = mesh.fill(under)
    rho[mesh.box(depth=(0, 2))] = top
    found = SectionSolver(mesh, survey).response(rho)
    true = exact(survey, top, under, 2)
    np.testing.assert_allclose(found, true, rtol=0.025)
    assert np.median(np.abs(found / true - 1)) < 0.01


def test_derivatives():
    survey = equatorial(1.5, count=10, most=5)
    mesh = wx.Mesh2D.from_survey(survey, cells=2)
    solver = SectionSolver(mesh, survey)
    rng = np.random.default_rng(0)
    rho = np.exp(rng.normal(3, 1, mesh.n_cells))
    found, change = solver.sensitivity(rho)
    np.testing.assert_allclose(found, solver.response(rho))
    np.testing.assert_allclose(change.sum(axis=1), 1)
    step = 1e-5 * rng.normal(size=mesh.n_cells)
    more = solver.response(rho * np.exp(step))
    less = solver.response(rho * np.exp(-step))
    np.testing.assert_allclose(
        np.log(more / less) / 2, change @ step, atol=1e-9
    )


def test_the_line_itself_does_not_change():
    usual = wx.make_survey("pole_dipole", n_electrodes=16, spacing=2)
    table = usual.to_frame().assign(a_aside=0.0)
    survey = ElectricalSurvey(table)
    assert not survey.beside
    # Everything at the same distance from the line is a line.
    moved = {f"{p}_aside": 3.0 for p in "amn"}
    moved = ElectricalSurvey(table.assign(**moved))
    assert moved.beside and moved.arrays == usual.arrays
    mesh = wx.Mesh2D.from_survey(usual)
    rho = mesh.fill(100)
    rho[mesh.box(x=(10, 20), depth=(2, 6))] = 10
    np.testing.assert_allclose(
        SectionSolver(mesh, moved).response(rho),
        SectionSolver(mesh, usual).response(rho),
        rtol=2e-3,
    )


def test_the_survey_keeps_the_distances():
    survey = equatorial(1.5)
    assert survey.beside and not survey.buried
    assert survey.spacing == 1 and len(survey.stations) == 20
    assert survey.arrays == {"beside the line": len(survey)}
    # The formula of the manual of Res2dinv, appendix D.
    a = (survey.data["m"] - survey.data["a"]) / 2
    s = np.hypot(a, 1.5)
    np.testing.assert_allclose(
        survey.geometric_factor, np.pi * a * s / (s - a)
    )
    again = ElectricalSurvey(survey.to_frame())
    pd.testing.assert_frame_equal(again.data, survey.data)
    with pytest.raises(SurveyError, match="beside the line"):
        survey.with_electrodes(survey.electrodes)


def test_what_is_refused():
    survey = equatorial(12)
    mesh = wx.Mesh2D.from_survey(survey)
    with pytest.raises(ValidationError, match="12 m apart across"):
        SectionSolver(mesh, survey)
    near = equatorial(1)
    for name in ("pygimli", "simpeg"):
        with pytest.raises(ValidationError, match="beside the line"):
            wx.Ground2D(mesh, 1).response(near, solver=name)
    table = near.to_frame()
    table.loc[0, "m_aside"] = np.inf
    with pytest.raises(SurveyError, match="must be numbers"):
        ElectricalSurvey(table)
    path = pd.DataFrame({"easting": [0, 19], "northing": [0, 0]})
    values = near.with_data(resistivity=np.full(len(near), 50.0))
    # In a volume, the electrodes have their true places.
    lines = {"L1": (values, path), "L2": (values, path + [0, 5])}
    volume = wx.ERT3D().fit(lines)
    found = volume.block_.at(10, 2)["resistivity"]
    assert np.allclose(found, 50, rtol=0.02)


@pytest.fixture(scope="module")
def measured():
    survey = equatorial(1.5, count=30)
    mesh = wx.Mesh2D.from_survey(survey)
    rho = mesh.fill(100)
    rho[mesh.box(x=(12, 17), depth=(1, 4))] = 10
    ground = wx.Ground2D(mesh, rho, chargeability=(rho < 50) * 60.0)
    return ground.simulate(survey, noise=0.01, random_state=0)


def test_section(measured):
    ert = wx.ERT().fit(measured)
    table = ert.section_
    body = table["x"].between(13, 16) & table["depth"].between(1.5, 3)
    away = table["x"].between(20, 26) & (table["depth"] < 3)
    assert table[body]["resistivity"].median() < 25
    assert 80 < table[away]["resistivity"].median() < 120
    ert.plot(["measured", "calculated"])
    ert.plot_blocks()


def test_polarization(measured):
    table = wx.IP().fit(measured).section_
    body = table["x"].between(13, 16) & table["depth"].between(1.5, 3)
    assert table[body]["chargeability"].median() > 30


def test_under_water():
    wet = offset(1.5).with_water(20, depth=1)
    mesh = wx.Mesh2D.from_survey(wet)
    found = SectionSolver(mesh, wet).response(mesh.fill(20))
    np.testing.assert_allclose(found, 20, rtol=0.01)


def test_boreholes_and_beside():
    plan = wx.make_borehole_survey(
        {0: range(1, 7), 5: range(1, 7)}, stations=[1, 2, 3, 4]
    )
    table = plan.to_frame()
    for pole in "abmn":
        table[f"{pole}_aside"] = np.where(table[pole] == 0, 2.0, 0.0)
    both = ElectricalSurvey(table)
    mesh = wx.Mesh2D.from_survey(both)
    solver = SectionSolver(mesh, both)
    error = solver._uniform * both.geometric_factor - 1
    strong = both.signal > 0.1
    assert np.abs(error[strong]).max() < 0.08


def test_statistics_and_dates(measured):
    stats = wx.DataStatistics().fit(measured)
    stats.table("quality")
    stats.table("coverage")
    later = measured.with_data(
        resistivity=measured.data["resistivity"] * 0.8
    )
    change = wx.TimeLapse().fit({"one": measured, "two": later})
    ratio = change.sections_["two"] / change.sections_["one"]
    assert ratio.median() == pytest.approx(0.8, abs=0.02)


def write(path, survey, kind, *, general=False):
    """Write the file of Res2dinv that its manual describes."""
    aside = survey.aside.max()
    head = ["Beside", "1.0"]
    if general:
        head += ["11", str(kind), str(aside), "Type of", "0"]
    else:
        head += [str(kind), str(aside)]
    head += [str(len(survey)), "1", "0"]
    rows = []
    for row in survey.to_frame().itertuples():
        ends = [row.a, row.m, row.n]
        if general:
            place = " ".join(f"{x:g},0.0" for x in ends)
            rows.append(f"3 {place} {float(row.resistivity)!r}")
            continue
        words = [(min(ends) + max(ends)) / 2]
        if kind == 8:
            words += [row.m - row.a]
        else:
            words += [row.n - row.m, (row.m - row.a) / (row.n - row.m)]
        words = [f"{float(w)!r}" for w in (*words, row.resistivity)]
        rows.append(" ".join(words))
    path.write_text("\n".join([*head, *rows, "0,0,0,0,0"]))
    return wx.read_ert(path)


@pytest.mark.parametrize(
    ("kind", "general"), [(8, False), (10, False), (10, True)]
)
def test_file_of_res2dinv(tmp_path, kind, general):
    survey = equatorial(1.5) if kind == 8 else offset(1.5)
    values = np.linspace(20, 80, len(survey))
    survey = survey.with_data(resistivity=values)
    path = tmp_path / "beside.dat"
    found = write(path, survey, kind, general=general)
    assert "1.5 m beside the line" in " ".join(found.log)
    np.testing.assert_allclose(
        np.abs(found.geometric_factor), survey.geometric_factor
    )
    np.testing.assert_allclose(found.data["resistivity"], values)
    np.testing.assert_allclose(
        found.pseudo_position(), survey.pseudo_position(), atol=1e-6
    )


def test_general_file_with_two_dipoles(tmp_path):
    path = tmp_path / "beside.dat"
    path.write_text("\n".join(["T", "1", "11", "8", "1.5"]))
    with pytest.raises(SurveyError, match="array number 8"):
        wx.read_ert(path)


def test_table_whose_dipole_is_turned():
    table = offset(1.5).to_frame()
    table["resistance"] = 1.0
    turned = table.rename(
        columns={
            **{"m": "n", "n": "m"},
            **{"m_aside": "n_aside", "n_aside": "m_aside"},
        }
    )
    found = wx.read_ert(turned)
    assert "exchanged" in " ".join(found.log)
    np.testing.assert_allclose(
        found.geometric_factor, offset(1.5).geometric_factor
    )
