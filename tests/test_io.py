import warnings

import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import SurveyError, ValidationError, WatexWarning
from watex.io import read_erp, read_soundings, read_ves
from watex.survey import gradient_factor


@pytest.fixture
def write(tmp_path):
    def _write(text, name="line.csv", encoding="utf8"):
        path = tmp_path / name
        path.write_bytes(text.encode(encoding))
        return path

    return _write


@pytest.mark.parametrize(
    "text",
    [
        "pk,x,y,rho\n0,0,0,120.5\n10,6,8,80\n",
        "pk;x;y;rho\r\n0;0;0;120,5\r\n10;6;8;80\r\n\r\n",
        "pk\tx\ty\trho\n0\t0\t0\t120,5\n10\t6\t8\t80\n",
        "\n  pk  x  y  rho\n  0  0  0  120.5\n  10  6  8  80\n",
        '"pk","x","y","rho"\n"0","0","0","120.5"\n"10","6","8","80"\n',
        "pk,x,y,rho,\n0,0,0,120.5,\n10,6,8,80,\n",
    ],
    ids=["comma", "french", "tab", "spaces", "quotes", "trailing"],
)
def test_text_formats(write, text):
    frame = read_erp(write(text))
    assert frame.columns.tolist() == [
        "station",
        "resistivity",
        "easting",
        "northing",
    ]
    assert frame["resistivity"].tolist() == [120.5, 80]
    assert frame["northing"].tolist() == [0, 8]


@pytest.mark.parametrize("encoding", ["utf-8-sig", "cp1252", "utf-16"])
def test_encodings(write, encoding):
    text = "station,résistivité\n0,5\n10,6\n"
    frame = read_erp(
        write(text, encoding=encoding),
        columns={"résistivité": "resistivity"},
    )
    assert frame["resistivity"].tolist() == [5, 6]


def test_excel_sheets(tmp_path):
    path = tmp_path / "survey.xlsx"
    with pd.ExcelWriter(path) as book:
        for name, rho in (("l1", 100), ("l2", 200)):
            table = pd.DataFrame({"PK": [0, 10], "Rho": [rho, rho]})
            table.to_excel(book, sheet_name=name, index=False)
    first = read_erp(path)
    assert first["resistivity"].iloc[0] == 100
    assert "'l2'" in first.attrs["log"][0]
    assert read_erp(path, sheet="l2")["resistivity"].iloc[0] == 200
    assert read_erp(path, sheet=1)["resistivity"].iloc[0] == 200
    with pytest.raises(SurveyError, match="Sheets are: 'l1', 'l2'"):
        read_erp(path, sheet="l3")


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "is empty"),
        ("station,rho\n", "no data rows"),
        ("0,120\n10,80\n", "no column names"),
        ("station,rho\n0,120,5\n", "Data row 1 .* has 3 values"),
        ("station,rho\n0,120\n10,dry\n", "numbers only"),
        ("station,rho\n0,120\n10,\n", "missing or infinite"),
        ("station,rho\n0,120\n10,-4\n", "zero or negative"),
        (
            "station,rho\n0,120\n0,130\n",
            "Station 0 appears more than once",
        ),
        (
            "name,rho\na,120\n",
            "'station' not found, and there are no coordinates",
        ),
        ("station,value\n0,120\n", "'resistivity' not found"),
    ],
)
def test_erp_errors_explain(write, text, message):
    with pytest.raises(SurveyError, match=message):
        read_erp(write(text))


def test_wrong_source(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_erp(tmp_path / "absent.csv")
    with pytest.raises(SurveyError, match="type list"):
        read_erp([1, 2])


def test_erp_sorts_and_logs_without_changing_the_input():
    field = pd.DataFrame({"pk": [10, 0], "rho": [80, 120]})
    before = field.copy()
    frame = read_erp(field)
    assert frame["station"].tolist() == [0, 10]
    assert frame["resistivity"].tolist() == [120, 80]
    assert any("sorted" in line for line in frame.attrs["log"])
    pd.testing.assert_frame_equal(field, before)


def test_stations_from_coordinates():
    metres = pd.DataFrame(
        {"x": [0, 6, 12], "y": [0, 8, 16], "rho": [1, 2, 3]}
    )
    assert read_erp(metres)["station"].tolist() == [0, 10, 20]
    pytest.importorskip("pyproj")
    degrees = pd.DataFrame(
        {"lon": [-6.5, -6.5], "lat": [9.5, 9.501], "rho": [1, 2]}
    )
    np.testing.assert_allclose(
        read_erp(degrees)["station"], [0, 110.6], atol=0.5
    )


def test_one_coordinate_alone_is_ignored():
    frame = read_erp(
        pd.DataFrame({"pk": [0, 10], "x": [5, 6], "rho": [1, 2]})
    )
    assert "easting" not in frame
    assert any("ignored" in line for line in frame.attrs["log"])


def test_jump_in_coordinates_warns_at_the_call():
    field = pd.DataFrame(
        {
            "pk": [0, 10, 20],
            "x": [0, 10, 500],
            "y": [0, 0, 0],
            "rho": [1, 2, 3],
        }
    )
    with pytest.warns(
        WatexWarning, match="490 m between stations 10 and 20"
    ) as seen:
        read_erp(field)
    assert seen[0].filename == __file__


def test_ves_one_and_several(write):
    path = write(
        "AB/2,MN/2,SE1,SE2\n1,0.4,94,29\n2,0.4,118,50\n3,1,120,\n"
    )
    with pytest.raises(
        SurveyError, match="'SE1', 'SE2'.*sounding='SE1'"
    ):
        read_ves(path)
    second = read_ves(path, sounding="SE2")
    assert second.columns.tolist() == ["ab2", "mn2", "resistivity"]
    assert second["resistivity"].tolist() == [29, 50]
    assert "1 row(s) without resistivity" in second.attrs["log"][-1]
    assert len(read_soundings(path)["SE1"]) == 3
    with pytest.raises(ValidationError, match="Did you mean 'SE2'"):
        read_ves(path, sounding="SE22")


def test_identical_soundings_and_coordinates():
    field = pd.DataFrame(
        {
            "AB/2": [1, 2],
            "x": [7, 7],
            "SE1": [1, 2],
            "SE2": [1, 2],
            "note": ["", "wet"],
        }
    )
    assert list(read_soundings(field)) == ["SE1", "SE2"]


def test_full_spacing_is_never_guessed():
    field = pd.DataFrame(
        {"AB": [2, 4], "MN": [0.8, 0.8], "rho": [90, 80]}
    )
    with pytest.raises(SurveyError, match="full spacing or half"):
        read_ves(field)
    full = read_ves(field, columns={"AB": "ab", "MN": "mn"})
    assert full["ab2"].tolist() == [1, 2]
    assert full["mn2"].tolist() == [0.4, 0.4]
    half = read_ves(field, columns={"AB": "ab2", "MN": "mn2"})
    assert half["ab2"].tolist() == [2, 4]
    assert field["AB"].tolist() == [2, 4]


def test_ves_errors_explain():
    with pytest.raises(
        SurveyError, match="MN must be smaller than AB"
    ):
        read_ves(
            pd.DataFrame(
                {"ab2": [1, 2], "mn2": [0.4, 5], "rho": [1, 2]}
            )
        )
    with pytest.raises(SurveyError, match="No resistivity column"):
        read_ves(pd.DataFrame({"ab2": [1, 2], "mn2": [0.4, 0.5]}))
    with pytest.raises(SurveyError, match="'ab2' not found"):
        read_ves(pd.DataFrame({"rho": [1, 2]}))


def test_clean_file_has_no_warning(write):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        frame = read_erp(write("station,resistivity\n0,1\n10,2\n"))
    assert frame.attrs["log"] == []


def test_table_with_title_and_names_on_two_lines(tmp_path):
    path = tmp_path / "field.csv"
    path.write_text(
        'Campagne de forage,,,\nVillage,Z,AE,"Q, essai"\n'
        ',(m),(m),(m3/h)\nA,197,"66 - 72,2",5\nB,196,58,4\n'
    )
    table = wx.read_boreholes(
        path, columns={"Q, essai (m3/h)": "flow"}
    )
    assert table["inflow_bottom"].tolist() == [72.2, 58]
    assert table["flow"].tolist() == [5, 4]


def test_profiles_of_several_lines():
    table = pd.DataFrame(
        {
            "line": [100.0, 100.0, 200.0, 200.0, None],
            "station": [0, 10, 0, 10, 0],
            "rho": [1, 2, 3, 4, 5],
        }
    )
    lines = wx.read_profiles(table)
    assert list(lines) == ["100", "200"]
    assert "without a line" in lines["200"].attrs["log"][0]
    one = wx.read_erp(table, line=200)
    assert one["resistivity"].tolist() == [3, 4]
    with pytest.raises(SurveyError, match="holds 2 lines"):
        wx.read_erp(table)
    with pytest.raises(ValidationError, match="line"):
        wx.read_erp(table, line=300)


def test_soundings_in_one_long_table():
    table = pd.DataFrame(
        {
            "sounding": ["S1", "S1", "S2", "S2"],
            "ab2": [1, 2, 1, 3],
            "resistivity": [10, 20, 30, 40],
        }
    )
    found = wx.read_soundings(table)
    assert list(found) == ["S1", "S2"]
    assert found["S2"]["ab2"].tolist() == [1, 3]


def test_gradient_keeps_the_first_reading():
    table = pd.DataFrame(
        {
            "Profils": [0, 0, 0, 0],
            "Stations": [10, 10, 10, 30],
            "ResCalc": [100.0, 100.0, 5.0, 80.0],
            "Chg": [1.0, 1.0, 2.0, 3.0],
        }
    )
    with pytest.warns(WatexWarning, match="different") as caught:
        found = wx.read_gradient(table)
    assert caught[0].filename == __file__
    assert found["resistivity"].tolist() == [100, 80]
    with pytest.raises(SurveyError, match="'voltage'"):
        wx.read_gradient(table[1:2], ab=2000, mn=20)
    with pytest.raises(SurveyError, match="together"):
        wx.read_gradient(table[1:2], ab=2000)


def test_gradient_units():
    table = pd.DataFrame(
        {"line": 0, "station": [0, 20], "Vp": 10.0, "I": 0.5}
    )
    usual = wx.read_gradient(table, ab=1000, mn=20)
    other = wx.read_gradient(
        table.assign(Vp=0.01, I=500.0),
        ab=1000,
        mn=20,
        voltage_unit="V",
        current_unit="mA",
    )
    np.testing.assert_allclose(
        usual["resistivity"], other["resistivity"]
    )


def test_gradient_with_a_short_ab():
    line, station = np.meshgrid(
        np.arange(-300, 301, 100), np.arange(-490, 491, 20)
    )
    table = pd.DataFrame(
        {"line": line.ravel(), "station": station.ravel()}
    )
    noise = np.random.default_rng(0).normal(0, 0.2, len(table))
    factor = gradient_factor(
        table["station"], table["line"], ab=3000, mn=20
    )
    table["Vp"] = 3e6 * np.exp(noise) / factor
    table["I"] = 1.0

    def notes(ab):
        log = wx.read_gradient(table, ab=ab, mn=20).attrs["log"]
        return [n for n in log if "as AB = " in n]

    assert notes(3000) == notes(4000) == []
    assert len(notes(1500)) == 1
    # Too few lines to say anything.
    table = table[table["line"].abs() <= 100]
    assert notes(1500) == []


def test_gradient_factor_is_the_one_of_four_electrodes():
    k = gradient_factor(100, ab=400, mn=20)
    am, bm, an, bn = 290, 110, 310, 90
    known = 2 * np.pi / (1 / am - 1 / bm - 1 / an + 1 / bn)
    assert k == pytest.approx(known)
    with pytest.raises(ValidationError, match="between"):
        gradient_factor(200, ab=400, mn=20)


def test_boreholes_west_and_far():
    table = pd.DataFrame(
        {
            "Village": ["A", "B", "C"],
            "X": ["003° 22' 00''"] * 3,
            "Y": ["07° 14' 00''", "06° 53' 00''", "00° 00' 07''"],
            "Q": ["5", "sec", "0,5"],
        }
    )
    with pytest.warns(WatexWarning) as caught:
        found = wx.read_boreholes(table)
    assert "east or west" in str(caught[0].message)
    assert str(caught[1].message).endswith("removed: C.")
    assert caught[1].filename == __file__
    assert found["longitude"].isna().tolist() == [False, False, True]
    assert found["flow"].isna().tolist() == [False, True, False]


def test_file_of_pygimli(tmp_path):
    path = tmp_path / "line.data"
    path.write_text(
        "5\n# x z\n0 0\n1 0.5\n2 1\n3 1\n4 1\n"
        "2# measurements\n# a b m n rhoa/Ohmm err\n"
        "1 4 2 3 100 0.02\n2 5 3 4 120 0.03\n0\n"
    )
    survey = wx.read_ert(path)
    assert len(survey) == 2
    assert survey.electrodes["x"].tolist() == [0, 1, 2, 3, 4]
    assert np.ptp(survey.topography["elevation"]) == 1
    assert survey.data["error"].tolist() == [0.02, 0.03]


@pytest.mark.parametrize(
    "text",
    [
        "Name of a line\n5\n",
        "2\n# x z\n0 0\n1 0\n1\n# a b m n r\n1 9 1 2 3\n",
        "2\n# x z\n0 0\n1 0\n1\n# a b m n i\n1 2 1 2 3\n",
    ],
)
def test_wrong_file_of_pygimli(tmp_path, text):
    path = tmp_path / "line.data"
    path.write_text(text)
    with pytest.raises(SurveyError, match=r"line\.data"):
        wx.read_ert(path)


BERT = """4# Number of electrodes
# x z position for each electrode
0 10
5 11
10 11.5
15 12
2# Number of data
# a b m n i/mA u/mV err/%
1 4 2 3 100 50 0
1 2 3 4 200 -40 1.5 \t\t1
"""


def test_reads_the_units_of_bert(tmp_path):
    path = tmp_path / "line.ohm"
    path.write_text(BERT)
    survey = wx.read_ert(path)
    np.testing.assert_allclose(
        np.abs(survey.data["resistance"]), [0.5, 0.2]
    )
    # An error of 0 is a very small one.
    np.testing.assert_allclose(survey.data["error"], [1e-6, 0.015])
    assert survey.topography["elevation"].iloc[-1] == 12


WINDOWS = """Line of ABEM
2.00
11
15
Type of measurement (0=app.resistivity,1=resistance)
1
Type of geometric factor (0=Horizontal distance,1=Linear distance)
0
2
2
11
Chargeability
mV/V
2 0.01 0.1 0.3 1.00 1.00
4 0 5 6 8 2 6 4 7 2.5 8.0 4.0
4 2 6 8 9 4 7 6 8 3.5 4.0 2.0
"""


def test_reads_the_windows_of_time_of_abem(tmp_path):
    path = tmp_path / "line.dat"
    path.write_text(WINDOWS + "1\n0\n")
    survey = wx.read_ert(path)
    # The second window is three times longer.
    np.testing.assert_allclose(survey.data["chargeability"], [5, 2.5])
    np.testing.assert_allclose(survey.data["resistance"], [2.5, 3.5])
    assert survey.topography["elevation"].tolist() == [5, 6, 7, 8, 9]
    assert "2 windows of time" in " ".join(survey.log)


def test_windows_of_time_that_do_not_agree(tmp_path):
    path = tmp_path / "line.dat"
    path.write_text(WINDOWS.replace("2 0.01", "3 0.01"))
    with pytest.raises(SurveyError, match="windows of time"):
        wx.read_ert(path)


def test_reads_the_elevation_in_y_of_bert(tmp_path):
    # BERT writes the elevation of a line in y, and zeros in z.
    lines = BERT.replace(
        "# x z position for each electrode", "# x y z"
    )
    for row in ("0 10", "5 11", "10 11.5", "15 12"):
        lines = lines.replace(f"\n{row}\n", f"\n{row} 0\n")
    path = tmp_path / "line.ohm"
    path.write_text(lines)
    height = wx.read_ert(path).electrodes["elevation"]
    assert height.tolist() == [10, 11, 11.5, 12]
