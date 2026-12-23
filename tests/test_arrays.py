"""Every electrode array, from the file to the section."""

import numpy as np
import pandas as pd
import pytest
from test_syscal import write

import watex as wx
from watex.exceptions import SurveyError
from watex.forward import LayeredEarth
from watex.survey import ElectricalSurvey

NAMES = {
    "wenner": "Wenner",
    "wenner_beta": "Wenner beta",
    "wenner_gamma": "Wenner gamma",
    "schlumberger": "Schlumberger",
    "gradient": "gradient",
    "dipole_dipole": "dipole-dipole",
    "pole_dipole": "pole-dipole",
    "pole_pole": "pole-pole",
}


def simulate(array):
    """A conductive zone of 30 ohm.m in a rock of 300 ohm.m."""
    longer = "wenner" in array or array == "gradient"
    plan = wx.make_survey(
        array,
        n_electrodes=20,
        spacing=5,
        dipoles=(1, 2, 3, 4) if longer else (1, 2),
    )
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(300)
    rho[mesh.box(x=(40, 60), depth=(3, 15))] = 30
    return wx.Ground2D(mesh, rho).simulate(plan, random_state=0)


@pytest.mark.parametrize("array", NAMES)
def test_from_the_file_to_the_section(array, tmp_path):
    line = simulate(array)
    assert set(line.arrays) == {NAMES[array]}
    # An instrument writes a place for a far electrode too.
    places = line.to_frame()[[*"abmn"]].fillna({"b": -3e3, "n": 4e3})
    rho = line.data["resistivity"]
    path = write(tmp_path / "L.bin", places.to_numpy(), rho)
    found = wx.read_ert(path)
    assert found.arrays == line.arrays
    assert len(found.electrodes) == 20
    np.testing.assert_allclose(
        np.sort(found.data["resistivity"]), np.sort(rho), rtol=1e-3
    )
    ert = wx.ERT().fit(found)
    assert ert.misfit_ < 6
    section = ert.section_[ert.section_["depth"].between(4, 9)]
    zone = section["x"].between(43, 57)
    away = section["x"].between(10, 25)
    ratio = (
        section["resistivity"][away].median()
        / section["resistivity"][zone].median()
    )
    assert ratio > 2


@pytest.mark.parametrize(
    ("number", "name", "place"),
    [
        (1, "Wenner", (0, 30, 10, 20)),
        (4, "Wenner beta", (10, 0, 20, 30)),
        (5, "Wenner gamma", (0, 20, 10, 30)),
    ],
)
def test_wenner_arrays_of_res2dinv(tmp_path, number, name, place):
    path = tmp_path / "line.dat"
    path.write_text(
        f"line\n10\n{number}\n2\n0\n0\n0 10 100\n10 10 120\n0\n0\n"
    )
    line = wx.read_ert(path)
    assert line.arrays == {name: 2}
    assert line.to_frame().loc[0, [*"abmn"]].tolist() == [*place]


def test_names_of_mixed_measurements():
    rows = [
        (0, 30, 10, 20),  # Wenner
        (10, 20, 0, 30),  # The same, current and voltage exchanged
        (0, 50, 20, 30),
        (10, 0, 20, 30),
        (10, 0, 50, 60),
        (0, 100, 20, 30),
    ]
    table = pd.DataFrame(rows, columns=[*"abmn"])
    assert ElectricalSurvey(table[:2]).arrays == {"Wenner": 2}
    assert ElectricalSurvey(table[3:4]).arrays == {"Wenner beta": 1}
    # The other measurements tell the array of those that fit two.
    assert ElectricalSurvey(table).arrays == {
        "Schlumberger": 3,
        "dipole-dipole": 2,
        "gradient": 1,
    }


def test_far_electrode_keeps_the_sign_of_the_voltage():
    line = simulate("pole_dipole").to_frame()
    table = pd.DataFrame(
        {
            "a": 5e3,
            "b": line["a"],
            "m": line["m"],
            "n": line["n"],
            "resistance": -line["resistance"],
        }
    )
    found = wx.read_ert(table)
    assert found.arrays == {"pole-dipole": len(line)}
    np.testing.assert_allclose(
        found.data["resistivity"], line["resistivity"]
    )
    assert "infinite" in " ".join(found.log)


def test_gradient_with_a_long_line_keeps_both_electrodes():
    x = np.arange(480.0, 520, 5)
    table = pd.DataFrame(
        {"a": 0.0, "b": 1000.0, "m": x, "n": x + 5, "resistivity": 90}
    )
    assert set(wx.read_ert(table).arrays) == {"gradient"}


def test_half_schlumberger_sounding(tmp_path):
    ab2 = np.geomspace(3, 150, 12)
    ground = LayeredEarth([200, 40, 900], [3, 20])
    rho = ground.response(ab2, np.full(12, 0.5))
    places = np.column_stack(
        [ab2, np.full(12, 5e3), np.full(12, -0.5), np.full(12, 0.5)]
    )
    path = write(tmp_path / "SE1.bin", places, rho)
    assert wx.read_syscal(path).attrs["kind"] == "sounding"
    table = wx.read_ves(path)
    np.testing.assert_allclose(table["ab2"], ab2, rtol=1e-4)
    assert "half a Schlumberger" in " ".join(table.attrs["log"])
    ves = wx.VerticalSounding(n_layers=3).fit(path)
    np.testing.assert_allclose(ves.depth_, [3, 23], rtol=0.15)


@pytest.mark.parametrize("b", [-10.0, 6e3])
def test_profile_with_dipoles(tmp_path, b):
    x = np.arange(0, 60, 10.0)
    places = np.column_stack(
        [x, x + b if b < 0 else np.full(6, b), x + 30, x + 40]
    )
    path = write(tmp_path / "L1.bin", places, np.full(6, 100.0))
    assert wx.read_syscal(path).attrs["kind"] == "profile"
    # Between both dipoles, and not under MN.
    middle = x + (15 if b < 0 else 17.5)
    np.testing.assert_allclose(wx.read_erp(path)["station"], middle)


def test_wenner_sheet_with_one_distance():
    field = pd.DataFrame({"a (m)": [1, 2, 4], "rho": [90, 80, 50]})
    table = wx.read_ves(field)
    assert table["ab2"].tolist() == [1.5, 3, 6]
    assert table["mn2"].tolist() == [0.5, 1, 2]
    assert "Wenner" in " ".join(table.attrs["log"])


def test_dipole_sounding_is_a_section(tmp_path):
    n = np.arange(1, 7.0)
    places = np.column_stack([-n * 5, -n * 5 - 5, n * 5, n * 5 + 5])
    path = write(tmp_path / "S.bin", places, np.full(6, 100.0))
    assert wx.read_ert(path).arrays == {"dipole-dipole": 6}
    with pytest.raises(SurveyError, match="read_ert"):
        wx.read_ves(path)
