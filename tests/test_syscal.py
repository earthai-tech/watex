"""Files of a Syscal, of Prosys, of WinSev and of a GPS."""

import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import (
    SurveyError,
    ValidationError,
    WatexWarning,
)
from watex.io._syscal import _RECORD, _RECORD_X


def write(path, places, rho, *, y=0.0, voltage=None, deviation=0.1):
    """Write what a Syscal Pro would record, with 100 mA."""
    data = np.zeros(len(places), _RECORD)
    data["x"] = places
    data["y"][:, 2:] = y
    data["name"] = b"not used  "
    data["resistivity"], data["current"] = rho, 100
    data["deviation"], data["stack"] = deviation, 3
    data["date"] = 46000.25
    p = np.stack([data["x"], data["y"]], -1).astype(float)

    def near(i, j):
        return 1 / np.linalg.norm(p[:, i] - p[:, j], axis=1)

    k = 2 * np.pi / (near(0, 2) - near(1, 2) - near(0, 3) + near(1, 3))
    data["voltage"] = data["resistivity"] / k * 100
    for i, v in (voltage or {}).items():
        data["voltage"][i] = v
    header = b"\0\0\x02\0SYSCAL Pro at 01/01/2026 08:00:00"
    path.write_bytes(header.ljust(1029, b"\0") + data.tobytes())
    return path


AB2 = np.array([2.0, 5, 10, 20, 50])
SOUNDING = np.column_stack(
    [-AB2, AB2, np.full(5, -0.5), np.full(5, 0.5)]
)
RHO = [500.0, 300, 120, 200, 400]


def test_sounding(tmp_path):
    path = write(tmp_path / "SE1.bin", SOUNDING, RHO)
    field = wx.read_syscal(path)
    assert field.attrs["kind"] == "sounding"
    assert field["date"][0] == pd.Timestamp("2025-12-09 06:00")
    assert field["deviation"].tolist() == [0.1] * 5
    table = wx.read_ves(path)
    assert table["ab2"].tolist() == AB2.tolist()
    assert table["mn2"].tolist() == [0.5] * 5
    assert table["resistivity"].tolist() == RHO
    with pytest.raises(SurveyError, match="Read it with read_ves"):
        wx.read_erp(path)


def test_profile(tmp_path):
    x = np.arange(0, 50, 10.0)
    places = np.column_stack([x, x + 30, x + 10, x + 20])
    path = write(tmp_path / "L1.bin", places, RHO)
    assert wx.read_syscal(path).attrs["kind"] == "profile"
    line = wx.read_erp(path)
    assert line["station"].tolist() == (x + 15).tolist()
    assert line["resistivity"].tolist() == RHO
    assert wx.read_ert(path).data["resistivity"].tolist() == RHO


def test_map(tmp_path):
    x = np.arange(-20, 30, 10.0)
    places = np.column_stack(
        [np.full(5, 200), np.full(5, -200), x - 5, x + 5]
    )
    files = [
        write(tmp_path / f"L{y}.bin", places, RHO, y=y)
        for y in (-100, 0, 100)
    ]
    assert wx.read_syscal(files[0]).attrs["kind"] == "map"
    found = wx.read_gradient(files)
    assert found["line"].unique().tolist() == [-100, 0, 100]
    assert found["station"][:5].tolist() == x.tolist()
    again = wx.read_gradient(files, ab=400, mn=10)
    assert again["resistivity"].to_numpy() == pytest.approx(
        found["resistivity"].to_numpy(), rel=1e-5
    )
    assert len(wx.read_erp(files[1])) == 5
    with pytest.raises(SurveyError, match="list of files is empty"):
        wx.read_gradient([])


def test_section(tmp_path):
    places = [[0, 5, 10, 15], [0, 5, 15, 20], [5, 10, 15, 20]]
    path = write(tmp_path / "ert.bin", places, [50, 60, 70])
    assert wx.read_syscal(path).attrs["kind"] == "line"
    assert len(wx.read_ert(path).data) == 3


def test_doubtful_readings(tmp_path):
    path = write(
        tmp_path / "SE1.bin",
        SOUNDING,
        RHO,
        voltage={1: -4.0},
        deviation=[0.1, 0.2, 0.1, 40, 0.3],
    )
    with pytest.warns(WatexWarning) as caught:
        table = wx.read_ves(path)
    texts = [str(w.message) for w in caught]
    assert "wrong sign" in texts[0] and "row(s) 1." in texts[0]
    assert "more than 5 %: row(s) 3." in texts[1]
    assert len(table) == 5
    with pytest.warns(WatexWarning, match="wrong sign"):
        clean = wx.read_syscal(path, max_deviation=5)
    assert len(clean) == 4
    # The table can go to the usual readers.
    assert len(wx.read_ves(clean)) == 4
    with pytest.raises(SurveyError, match="No reading"):
        wx.read_syscal(path, max_deviation=0.01)


def test_damaged_file(tmp_path):
    path = write(tmp_path / "SE1.bin", SOUNDING, RHO)
    path.write_bytes(path.read_bytes()[:-20])
    with pytest.raises(SurveyError, match="Export it as text"):
        wx.read_syscal(path)
    other = tmp_path / "other.csv"
    other.write_text("AB/2,rho\n1,2\n")
    with pytest.raises(SurveyError, match="not a file of a Syscal"):
        wx.read_syscal(other)


def test_text_with_spaces(tmp_path):
    names = " ".join(f"Spa.{i}" for i in range(5, 12))
    path = tmp_path / "L100.txt"
    path.write_text(
        " El-array Spa.1 Spa.2 Spa.3 Spa.4 Rho  Dev.  M   Sp   Vp  "
        f" In   Time {names} TM14 Stack\n"
        + "".join(
            f" Grad. RCTGL 200.00 -200.00 {m} {m + 10} 900.5 0.2 0.00"
            " -26.0 -30.5 41.2 2000 0.00 0.00 -100.00 -100.00 0.00 "
            "0.00 0.00 80 3 39.91 not used   1 0 24/08/2018\n"
            for m in (5, 15, 25)
        )
    )
    found = wx.read_gradient(path)
    assert found["line"].tolist() == [-100] * 3
    assert found["station"].tolist() == [10, 20, 30]


def test_text_with_tabs(tmp_path):
    path = tmp_path / "L1.txt"
    path.write_text(
        "\tEl-array\txA(m)\txB(m)\txM(m)\txN(m)\tRho (Ohm.m)\tDev.\t"
        "VMN (mV)\r\n"
        "\tSchlum\t5.00\t10.00\t0.00\t15.00\t106,20\t0.04\t48.6\r\n"
        "\tSchlum\t10.00\t15.00\t5.00\t20.00\t80.19\t0.34\t49.6\r\n"
        "\tSchlum\t15.00\t20.00\t10.00\t25.00\t0.00\t0.34\t49.6\r\n"
    )
    line = wx.read_erp(path)
    assert line["station"].tolist() == [7.5, 12.5]
    assert line["resistivity"].tolist() == [106.2, 80.19]
    assert "1 reading(s) without a positive" in str(line.attrs["log"])


def test_text_that_stops_after_the_current(tmp_path):
    path = tmp_path / "L200.bin"
    names = "Spa.1\tSpa.2\tSpa.3\tSpa.4\tRho \tDev.\t M  \tSp  "
    rows = [(0, 30, 10, 20), (0, 50, 20, 30), (10, 40, 20, 30)]
    path.write_text(
        f"\tEl-array\t{names}\tVp  \tIn  \n"
        + "".join(
            "\tSchlum. VES\t"
            + "\t".join(f"{x:.2f}" for x in row)
            + "\t147.25\t0.10\t0.00\t-77.01\t52.183\t22.267\n"
            for row in rows
        )
    )
    line = wx.read_ert(path)
    assert len(line) == 3
    assert line.data["resistivity"].tolist() == [147.25] * 3


def test_sequence_without_measurements(tmp_path):
    """Prosys can write a file from a sequence."""
    places = [[0, 5, 10, 15], [0, 5, 15, 20], [5, 10, 15, 20]]
    path = write(tmp_path / "L0.bin", places, [50, 0, 0])
    raw = path.read_bytes()
    header = b"\x02\0\0\x80\tCreated at 21/09/2021 09:20:33"
    path.write_bytes(header.ljust(1029, b"\0") + raw[1029:])
    with pytest.warns(WatexWarning, match="1 reading.* out of 3"):
        assert len(wx.read_syscal(path)) == 1


def test_winsev(tmp_path):
    path = tmp_path / "SE1.ws3"
    path.write_text(
        "3.5\r\n15,50000,50,4000,0,5\r\n20,43582,50,4335,0,11\r\n"
        "200,9034,100,3035,0,2105\r\n0,0,0,0,0,0\r\n"
        '58200,150,0\r\n228000,0,150\r\n0,0,0\r\n"0"\r\n'
    )
    table = wx.read_ves(path)
    assert table["ab2"].tolist() == [1.5, 2, 20]
    assert table["mn2"].tolist() == [0.5, 0.5, 1]
    assert table["resistivity"].tolist() == [500, 435.82, 90.34]
    assert "582 ohm.m over 1.5 m" in str(table.attrs["log"])
    path.write_text('0.5\r\n"0"\r\n')
    with pytest.raises(SurveyError, match="another version"):
        wx.read_ves(path)


GPS = (
    "Grid\tUTM\r\nDatum\tWGS 84\r\n\r\n"
    "Header\tName\tDescription\tType\tPosition\tAltitude\r\n\r\n"
)


def test_waypoints(tmp_path):
    path = tmp_path / "gps.txt"
    path.write_text(
        GPS
        + "Waypoint\t1\t\tUser Waypoint\t30 N 400000 800000\t410 m\r\n"
        "Waypoint\tEnd\t\tUser\t30 N 400030 800040\t1000 ft\r\n"
    )
    points = wx.read_waypoints(path)
    assert points["name"].tolist() == ["1", "End"]
    assert points["distance"].tolist() == [0, 50]
    assert points["elevation"].tolist() == pytest.approx([410, 304.8])
    assert points.attrs["log"] == ["UTM zone 30N."]
    line = pd.DataFrame(
        {
            **{"a": [0, 5], "b": [15, 20], "m": [5, 10]},
            **{"n": [10, 15], "resistivity": [50, 60]},
        }
    )
    ground = wx.read_ert(line, topography=path).topography
    assert ground["elevation"].tolist() == pytest.approx([410, 304.8])


def test_waypoints_in_degrees(tmp_path):
    path = tmp_path / "gps.txt"
    path.write_text(
        GPS + "Waypoint\t1\t\tUser Waypoint\tN7 30.000 W5 15.000\t\r\n"
    )
    points = wx.read_waypoints(path)
    x, y, _ = wx.utils.geo.to_utm([7.5], [-5.25])
    assert points["easting"][0] == pytest.approx(x[0])
    assert points["northing"][0] == pytest.approx(y[0])
    path.write_text(GPS + "Waypoint\t1\t\tUser\tsomewhere\t\r\n")
    with pytest.raises(SurveyError, match="was not understood"):
        wx.read_waypoints(path)
    path.write_text(GPS)
    with pytest.raises(SurveyError, match="no waypoint"):
        wx.read_waypoints(path)


def dipoles(rows, size=5.0):
    """Four electrodes for each row: B, A, M, N with a gap."""
    first = np.arange(rows)[:, None] * size
    return np.vstack(
        [first + size * np.array([1, 0, 1 + n, 2 + n]) for n in (1, 2)]
    )


def write_binx(path, places, rho, y, *, polarized=8.0):
    """Write what Prosys III saves, with 2 windows of the decay."""
    data = np.zeros(len(places), _RECORD_X)
    for i, pole in enumerate("abmn"):
        data[pole], data[f"y{pole}"] = places[:, i], y
    data["resistivity"], data["current"] = rho, 100
    k = wx.ElectricalSurvey(
        pd.DataFrame(places, columns=list("abmn")).assign(
            resistivity=rho
        )
    ).geometric_factor
    data["voltage"] = data["resistivity"] / k * 100
    data["chargeability"], data["stack"] = polarized, 4
    data["window"][:, :2] = [1.2 * polarized, 0.8 * polarized]
    data["width"][:, :2], data["delay"] = 80, 240
    data["deviation"], data["date"] = 30.0, 46000.25
    name = b"export Prosys III"
    header = bytes(12) + len(name).to_bytes(4, "little") + name
    header += bytes(12) + len(places).to_bytes(4, "little")
    path.write_bytes(header + data.tobytes())
    return path


def test_binx_with_several_lines(tmp_path):
    places = np.vstack([dipoles(6)] * 2)
    rho = np.arange(50.0, 74.0)
    y = np.repeat([4.0, 6.0], 12)
    path = write_binx(tmp_path / "site.binx", places, rho, y)
    with pytest.warns(WatexWarning, match="can still be good"):
        field = wx.read_syscal(path)
    assert field["resistivity"].tolist() == rho.tolist()
    assert field["decay_240_320"].tolist() == [9.6] * 24
    assert field["date"][0] == pd.Timestamp("2025-12-09 06:00")
    # With IP, the deviation is that of the chargeability.
    assert field["ip_deviation"].tolist() == [30.0] * 24
    assert "deviation" not in field
    with pytest.raises(SurveyError, match="step 'ip_errors'"):
        wx.read_syscal(path, max_deviation=5)
    with pytest.warns(WatexWarning, match="12 of 12"):
        line = wx.read_ert(path, line=6)
    assert line.data["resistivity"].tolist() == rho[12:].tolist()
    assert line.data["chargeability"].tolist() == [8.0] * 12
    with pytest.raises(SurveyError, match="2 lines, at y = 4, 6 m"):
        wx.read_ert(field)
    with pytest.raises(ValidationError, match="must be one of"):
        wx.read_ert(path, line="5")
    # A damaged file is refused, not read as something else.
    path.write_bytes(path.read_bytes()[:-7])
    with pytest.raises(SurveyError, match="Export it as text"):
        wx.read_syscal(path)


def test_line_beside_the_zero_of_the_site(tmp_path):
    places = dipoles(6)
    path = tmp_path / "L4.bin"
    write(path, places, np.full(12, 80.0), y=0.0)
    raw = bytearray(path.read_bytes())
    data = np.frombuffer(raw, _RECORD, len(places), 1029)
    data["y"][:] = 4
    path.write_bytes(raw)
    assert len(wx.read_ert(path)) == 12
    with pytest.raises(SurveyError, match="`line` is for"):
        wx.read_ert("L4.dat", line=4)
