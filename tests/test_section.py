"""Electrical sections: survey, mesh and 2D response."""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import SurveyError, ValidationError
from watex.forward import LayeredEarth, SectionSolver
from watex.survey import ElectricalSurvey

matplotlib.use("Agg")

ARRAYS = [
    "wenner",
    "schlumberger",
    "dipole_dipole",
    "pole_dipole",
    "pole_pole",
]
POLES = list("abmn")


def solver_for(survey, **mesh):
    return SectionSolver(wx.Mesh2D.from_survey(survey, **mesh), survey)


def contact(survey, limit, left, right):
    """Exact response of two rocks side by side (image method)."""
    x = np.append(survey.electrodes["x"], np.nan)
    total = 0
    for source, potential, sign in ("am+", "an-", "bm-", "bn+"):
        s = x[survey.data[source]]
        p = x[survey.data[potential]]
        near = np.where(s < limit, left, right)
        other = np.where(s < limit, right, left)
        k = (other - near) / (other + near)
        far = np.isnan(s) | np.isnan(p)
        r = np.where(far, 1, np.abs(s - p))
        same = (s < limit) == (p < limit)
        image = np.where(same & ~far, np.abs(2 * limit - s - p), 1)
        v = np.where(
            same, near * (1 / r + k / image), near * (1 + k) / r
        )
        total = total + np.where(far, 0, v) * float(sign + "1")
    return total / (2 * np.pi) * survey.geometric_factor


# Survey


@pytest.mark.parametrize(
    ("array", "factor", "depth"),
    [
        # Factors for a = 10 and n = 2, depths of Edwards (1977).
        ("wenner", 2 * np.pi * 10, 0.519 * 10),
        ("schlumberger", np.pi * 2 * 3 * 10, 0.925 * 10),
        ("dipole_dipole", np.pi * 2 * 3 * 4 * 10, 0.697 * 10),
        ("pole_dipole", 2 * np.pi * 2 * 3 * 10, None),
        ("pole_pole", 2 * np.pi * 20, 0.867 * 20),
    ],
)
def test_arrays(array, factor, depth):
    survey = wx.make_survey(
        array,
        n_electrodes=12,
        spacing=10,
        dipoles=[1],
        separations=[2],
    )
    np.testing.assert_allclose(survey.geometric_factor, factor)
    if depth:
        np.testing.assert_allclose(
            survey.pseudo_position()["depth"], depth, rtol=0.003
        )


def test_survey_values():
    survey = wx.make_survey("wenner", n_electrodes=10)
    full = survey.with_data(resistivity=np.full(len(survey), 50.0))
    ohm = full.data["resistance"]
    np.testing.assert_allclose(ohm * full.geometric_factor, 50)
    back = survey.with_data(resistance=ohm)
    np.testing.assert_allclose(back.data["resistivity"], 50)
    part = full.select(full.data["a"] == 0)
    assert 0 < len(part) < len(full)
    again = ElectricalSurvey(full.to_frame())
    pd.testing.assert_frame_equal(
        again.data, full.data, check_like=True
    )
    assert "resistivity" not in survey.data


def test_survey_errors():
    good = pd.DataFrame({"a": [0.0], "m": [10.0], "n": [20.0]})
    with pytest.raises(SurveyError, match="'m' not found"):
        ElectricalSurvey(good.drop(columns="m"))
    with pytest.raises(SurveyError, match="two electrodes at 10 m"):
        ElectricalSurvey(good.assign(n=10.0))
    with pytest.raises(SurveyError, match="can not have a voltage"):
        ElectricalSurvey(good.assign(a=15.0))
    with pytest.raises(SurveyError, match="needs a and m"):
        ElectricalSurvey(good.assign(a=np.nan))
    with pytest.raises(ValidationError, match="Did you mean 'wenner'"):
        wx.make_survey("wener")
    with pytest.raises(ValidationError, match="not enough"):
        wx.make_survey(n_electrodes=3)


# Reader


def res2dinv(kind, rows, after=(), before=()):
    lines = ["Test line", "5", str(kind), *before, str(len(rows))]
    lines += ["0", *after]
    lines += ["  ".join(map(str, row)) for row in rows]
    return "\n".join([*lines, "0", "0", ""])


@pytest.mark.parametrize(
    ("kind", "row", "places"),
    [
        (1, [10, 5], [10, 25, 15, 20]),
        (2, [10, 5], [10, None, 15, None]),
        (3, [10, 5, 2], [15, 10, 25, 30]),
        (6, [10, 5, 2], [10, None, 20, 25]),
        (6, [10, 5, -2], [25, None, 15, 10]),
        (7, [10, 5, 2], [10, 35, 20, 25]),
    ],
)
def test_res2dinv_arrays(tmp_path, kind, row, places):
    path = tmp_path / "line.dat"
    path.write_text(res2dinv(kind, [[*row, 120.0]], after=["0"]))
    survey = wx.read_ert(path)
    found = survey.to_frame().iloc[0]
    expected = np.array(places, dtype=float)
    np.testing.assert_array_equal(found[POLES].to_numpy(), expected)
    assert found["resistivity"] == 120


def general(rows, *, topography=()):
    return "\n".join(
        [
            "General array with IP",
            "10.0",
            "11",
            "0",
            "Type of measurement (0=app. resistivity,1=resistance)",
            "1",
            f"{len(rows)}   ",
            "1",
            "1",
            "Phase Angle",
            "mrad",
            "0,0.15625",
            "Error estimate for data present",
            "Type of error estimate (0=same unit as data)",
            "0",
            *rows,
            *topography,
        ]
    )


def test_field_format_with_phase(tmp_path):
    rows = [
        "3 -20.0 0.0  40.0 0.0  80.0 0.0  9.5E-002 1.9E-003 8.0 0.5",
        "3 100.0 0.0  40.0 0.0  80.0 0.0  3.0E-002 6.0E-004 -2.0 0.8",
    ]
    path = tmp_path / "L22.dat"
    path.write_text(
        general(
            rows, topography=["1", "2", "-20 90", "100 114", "1", "0"]
        )
    )
    survey = wx.read_ert(path)
    # In the second line, N is nearer to the current than M.
    assert survey.to_frame()["m"].tolist() == [40, 80]
    assert (survey.data["resistivity"] > 0).all()
    assert survey.data["phase"].tolist() == [-8, 2]
    np.testing.assert_allclose(survey.data["error"], 0.02)
    assert survey.electrodes["elevation"].tolist() == [
        90,
        102,
        110,
        114,
    ]
    log = " ".join(survey.log)
    assert "sign of the phase was changed" in log
    assert "exchanged in 1 measurement" in log


def test_table_and_topography(tmp_path):
    survey = wx.make_survey("pole_dipole", n_electrodes=8)
    table = survey.with_data(
        resistance=1 / survey.geometric_factor
    ).to_frame()
    # The same line with M and N exchanged, and signed resistances.
    table[["m", "n"]] = table[["n", "m"]].to_numpy()
    table["resistance"] *= -1
    table.columns = ["A", "B", "M", "N", "R", "rho"]
    table = table.drop(columns=["B", "rho"])
    table.to_csv(tmp_path / "line.csv", index=False)
    ground = pd.DataFrame({"Distance": [0, 20], "Z": [100, 110]})
    ground.to_csv(tmp_path / "ground.csv", index=False)
    read = wx.read_ert(
        tmp_path / "line.csv",
        topography=tmp_path / "ground.csv",
        columns={"R": "resistance"},
    )
    assert read.data["resistance"].gt(0).all()
    assert read.electrodes["elevation"].iloc[2] == 105
    assert "extended flat" in " ".join(read.log)


def test_another_ground_keeps_the_resistances():
    plan = wx.make_survey("wenner", n_electrodes=8, spacing=5)
    line = plan.with_data(resistivity=np.full(len(plan), 100.0))
    hill = pd.DataFrame({"x": [35, 0], "elevation": [21, 0]})
    after = line.with_topography(hill)
    for name in ("resistance", "a"):
        np.testing.assert_allclose(after.data[name], line.data[name])
    assert after.electrodes["elevation"].iloc[-1] == 21
    assert (after.data["resistivity"] > 101).all()

    # With a tape, 35 m on this slope are 28 m on the map.
    tape = line.with_topography(hill, along_ground=True)
    assert tape.electrodes["x"].iloc[-1] == pytest.approx(28)
    np.testing.assert_allclose(tape.data["resistivity"], 100)
    steep = pd.DataFrame({"x": [0, 10], "elevation": [0, 11]})
    with pytest.raises(SurveyError, match="horizontal distances"):
        line.with_topography(steep, along_ground=True)


@pytest.mark.parametrize("height", [0.1, 7, 30, 31])
def test_draw_measurements_on_a_slope(height):
    # The rows of the pseudosection are not exactly level.
    plan = wx.make_survey("dipole_dipole", n_electrodes=32, spacing=5)
    line = plan.with_data(resistivity=np.arange(1.0, len(plan) + 1))
    slope = pd.DataFrame(
        {"x": [0, 155], "elevation": [100, 100 + height]}
    )
    ax = line.with_topography(slope).plot()
    assert ax.get_ylabel() == "Pseudo-depth (m)"
    plt.close(ax.figure)


def test_file_with_distances_on_the_slope(tmp_path):
    path = tmp_path / "slope.dat"
    rows = ["3 0 0 10 0 20 0 1 0.01 8 0.5"]
    path.write_text(
        general(rows, topography=["2", "2", "0 100", "20 112", "1"])
    )
    survey = wx.read_ert(path)
    assert survey.electrodes["x"].tolist() == [0, 8, 16]
    assert survey.electrodes["elevation"].tolist() == [100, 106, 112]
    assert "follow the slope" in " ".join(survey.log)


def test_reader_errors(tmp_path):
    path = tmp_path / "line.dat"
    path.write_text(res2dinv(9, [[0, 5, 1]]))
    with pytest.raises(SurveyError, match="number 9"):
        wx.read_ert(path)
    path.write_text("title\n5\nnothing")
    with pytest.raises(SurveyError, match="Res2dinv format"):
        wx.read_ert(path)
    path.write_text(general(["3 0 0 10 0 20 0 1 1 1 1"] * 2)[:-30])
    with pytest.raises(SurveyError):
        wx.read_ert(path)
    with pytest.raises(SurveyError, match="no resistance"):
        wx.read_ert(pd.DataFrame({"a": [0], "m": [5]}))


# Mesh


def test_mesh():
    survey = wx.make_survey(n_electrodes=12, spacing=5)
    mesh = wx.Mesh2D.from_survey(survey, cells=3)
    assert np.isin(survey.electrodes["x"], mesh.x).all()
    assert mesh.centers["x"][mesh.inside].between(0, 55).all()
    box = mesh.box(x=(10, 20), depth=(0, 5))
    assert 0 < box.sum() < mesh.inside.sum()
    assert mesh.fill(1).dtype == float
    with pytest.raises(ValidationError, match="start at 0"):
        wx.Mesh2D([0, 1], [1, 2])
    with pytest.raises(ValidationError, match="not on a node"):
        SectionSolver(wx.Mesh2D([0, 7, 60], [0, 1]), survey)


# Response, against exact solutions


@pytest.mark.parametrize("array", ARRAYS)
@pytest.mark.parametrize("phase", [False, True])
def test_vertical_contact(array, phase):
    survey = wx.make_survey(array, n_electrodes=24)
    mesh = wx.Mesh2D.from_survey(survey)
    limit = mesh.x[np.searchsorted(mesh.x, 57.4)]
    left, right = 100.0, 10.0
    if phase:
        left, right = 100 * np.exp(-0.02j), 10 * np.exp(-0.1j)
    rho = np.where(mesh.centers["x"] < limit, left, right)
    found = SectionSolver(mesh, survey).response(rho)
    exact = contact(survey, limit, left, right)
    np.testing.assert_allclose(np.abs(found / exact), 1, atol=0.005)
    # The phase is within 0.1 mrad.
    assert np.abs(np.angle(found / exact)).max() < 1.5e-4


@pytest.mark.parametrize(
    "layers", [[100, 10, 300], [20, 500, 50], [300, 30]]
)
def test_layers(layers):
    survey = wx.make_survey("schlumberger", n_electrodes=24)
    mesh = wx.Mesh2D.from_survey(survey)
    wanted = [4, 14][: len(layers) - 1]
    limits = mesh.depth[np.searchsorted(mesh.depth, wanted)]
    rho = np.array(layers, dtype=float)[
        np.searchsorted(limits, mesh.centers["depth"])
    ]
    found = wx.Ground2D(mesh, rho).response(survey)
    place = survey.to_frame()
    exact = LayeredEarth(layers, np.diff([0, *limits])).response(
        (place["b"] - place["a"]) / 2, (place["n"] - place["m"]) / 2
    )
    np.testing.assert_allclose(found, exact, rtol=0.015)


def test_slope_is_like_flat_ground():
    flat = wx.make_survey(n_electrodes=20)
    slope = ElectricalSurvey(
        flat.to_frame()[POLES],
        pd.DataFrame({"x": [-2e3, 2e3], "elevation": [-1e3, 1e3]}),
    )
    # Distances are measured along the slope.
    np.testing.assert_allclose(
        solver_for(slope).geometric_factor,
        slope.geometric_factor,
        rtol=0.02,
    )
    np.testing.assert_allclose(
        solver_for(flat).geometric_factor, flat.geometric_factor
    )


@pytest.mark.parametrize("phase", [0, -50])
def test_sensitivity(phase):
    survey = wx.make_survey(n_electrodes=12, separations=[1, 3])
    solver = solver_for(survey, cells=2)
    rng = np.random.default_rng(0)
    size = solver.mesh.n_cells
    rho = np.exp(rng.normal(4, 0.5, size))
    if phase:
        rho = rho * np.exp(1e-3j * phase)
    response, change = solver.sensitivity(rho)
    np.testing.assert_allclose(response, solver.response(rho))
    np.testing.assert_allclose(change.sum(axis=1), 1)
    way, step = rng.normal(size=size), 1e-5
    more, less = (
        np.log(solver.response(rho * np.exp(s * way)))
        for s in (step, -step)
    )
    np.testing.assert_allclose(
        change @ way, (more - less) / (2 * step), atol=1e-6
    )


def test_simulate():
    survey = wx.make_survey(n_electrodes=20)
    mesh = wx.Mesh2D.from_survey(survey)
    ground = wx.Ground2D(mesh, 100, phase=-20)
    exact = ground.simulate(survey, noise=0, phase_noise=0)
    np.testing.assert_allclose(exact.data["resistivity"], 100)
    np.testing.assert_allclose(exact.data["phase"], -20)
    assert "error" not in exact.data
    one, two = (
        ground.simulate(survey, noise=0.05, random_state=0)
        for _ in range(2)
    )
    pd.testing.assert_frame_equal(one.data, two.data)
    spread = np.std(one.data["resistivity"] / 100)
    assert spread == pytest.approx(0.05, rel=0.2)
    with pytest.raises(ValidationError, match="more than 0"):
        wx.Ground2D(mesh, -5)
    with pytest.raises(ValidationError, match="one for each cell"):
        wx.Ground2D(mesh, [1, 2, 3])


def test_simulate_on_a_hill():
    flat = wx.make_survey(n_electrodes=20)
    x = flat.electrodes["x"]
    hill = pd.DataFrame(
        {"x": x, "elevation": 20 * np.exp(-(((x - 45) / 15) ** 2))}
    )
    survey = ElectricalSurvey(flat.to_frame()[POLES], hill)
    mesh = wx.Mesh2D.from_survey(survey)
    ground = wx.Ground2D(mesh, 100)
    np.testing.assert_allclose(ground.response(survey), 100)
    measured = ground.simulate(survey, noise=0).data
    # The hill changes the resistance of a uniform ground.
    solver = SectionSolver(mesh, survey)
    np.testing.assert_allclose(
        measured["resistance"] * solver.geometric_factor, 100
    )
    assert np.ptp(measured["resistivity"]) > 10


def test_plots():
    survey = wx.make_survey(n_electrodes=14)
    mesh = wx.Mesh2D.from_survey(survey)
    rho = mesh.fill(100)
    rho[mesh.box(x=(20, 40), depth=(2, 8))] = 5
    ground = wx.Ground2D(mesh, rho, phase=-10)
    assert ground.plot().get_ylabel() == "Elevation (m)"
    measured = ground.simulate(survey, random_state=0)
    for kind in ("resistivity", "phase"):
        ax = measured.plot(kind)
        assert ax.get_ylim()[1] == 0
    with pytest.raises(ValidationError, match="kind"):
        survey.plot()
    matplotlib.pyplot.close("all")


def test_surveyed_places_keep_the_resistances():
    plan = wx.make_survey("wenner", n_electrodes=6, spacing=2)
    line = wx.Ground2D(wx.Mesh2D.from_survey(plan), 100).simulate(
        plan, noise=0
    )
    # A GPS gives steps of 2.5 m on a slope.
    places = pd.DataFrame(
        {
            "easting": 500 + 1.5 * np.arange(6),
            "northing": 900 - 2.0 * np.arange(6),
            "elevation": np.arange(6.0),
        }
    )
    moved = line.with_electrodes(places)
    np.testing.assert_allclose(
        moved.electrodes["x"], 2.5 * np.arange(6)
    )
    assert moved.electrodes["elevation"].tolist() == [*range(6)]
    np.testing.assert_allclose(
        moved.data["resistance"], line.data["resistance"]
    )
    np.testing.assert_allclose(
        moved.data["resistivity"],
        # The distances on the slope, over those of the instrument.
        np.hypot(2.5, 1) / 2 * line.data["resistivity"],
    )
    assert "up to 2.5 m" in moved.log[-1]
    along = line.with_electrodes(pd.DataFrame({"x": range(6)}))
    assert along.electrodes["x"].max() == 5
    with pytest.raises(SurveyError, match="5 rows"):
        line.with_electrodes(places.head(5))
    with pytest.raises(SurveyError, match="same place"):
        line.with_electrodes(places.assign(easting=0, northing=0))
    with pytest.raises(SurveyError, match="needs `easting`"):
        line.with_electrodes(places[["elevation"]])
