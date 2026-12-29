"""Files of Res3dinv, in the formats of its manual."""

import numpy as np
import pytest

import watex as wx
from watex.exceptions import SurveyError


def lines_of(rows, joint=" "):
    return [joint.join(f"{v:g}" for v in row) for row in rows]


def write(path, *parts):
    text = []
    for part in parts:
        text += [part] if isinstance(part, str) else list(part)
    path.write_text("\n".join(text) + "\n")
    return path


def pole_pole(nx, ny, step=1.0, value=100.0):
    """C1 in a corner, and P1 at all the other places."""
    place = [
        (i * step, j * step) for j in range(ny) for i in range(nx)
    ]
    return [(0, 0, x, y, value) for x, y in place if x or y]


def dipoles(nx, ny, value=50.0):
    return [
        (i + 1, j, i, j, i + n + 1, j, i + n + 2, j, value + n)
        for j in range(ny)
        for i in range(nx - 3)
        for n in range(1, nx - 2 - i)
    ]


END = ["0", "0", "0", "0"]


def grid(nx, ny, number, step=1.0):
    return ["A title", f"{nx}", f"{ny}", f"{step}", f"{step}", number]


def test_pole_pole_grid(tmp_path):
    rows = pole_pole(4, 3, 0.5)
    file = write(
        tmp_path / "a.dat",
        grid(4, 3, "2", 0.5),
        str(len(rows)),
        lines_of(rows),
        END,
    )
    site = wx.read_ert3d(file)
    assert len(site) == 11 and len(site.points) == 12
    assert (site.data[["b", "n"]] == -1).all().all()
    assert np.allclose(site.data["resistivity"], 100)
    first = site.data["resistance"].iloc[0]
    assert np.isclose(first, 100 / (2 * np.pi * 0.5))


def test_lines_are_named_when_measured_alone(tmp_path):
    rows = dipoles(10, 3)
    file = write(
        tmp_path / "a.dat",
        grid(10, 3, "3"),
        str(len(rows)),
        lines_of(rows),
        END,
    )
    site = wx.read_ert3d(file)
    assert site.electrodes["line"].nunique() == 3
    # a = 1 and n = 2: a factor of -pi n (n + 1) (n + 2) a, with the
    # order C1, C2 of the manual.
    k = site.data["resistivity"] / site.data["resistance"]
    assert np.isclose(np.abs(k).min(), 6 * np.pi)


def test_general_array_with_resistances_and_mixed_poles(tmp_path):
    file = write(
        tmp_path / "a.dat",
        "Mixed",
        "4,2",
        "Nonuniform grid",
        "x-location of grid-lines",
        "0 1 2",
        "4",
        "y-location of grid-lines",
        "0 3",
        ["11", "0", "Type of data", "1", "3"],
        "4 1 0 0 0 2 0 4 0 0.5",
        "3 0 0 1 0 2 0 1.5",
        "2 0 3 1 3 2.5",
        END,
    )
    site = wx.read_ert3d(file)
    assert site.data["resistance"].tolist() == [0.5, 1.5, 2.5]
    far = site.data[["b", "n"]].to_numpy() == -1
    assert far.sum(axis=1).tolist() == [0, 1, 2]


def test_trapezes_with_heights(tmp_path):
    points = [
        [(3 * i, 3 * j + (i == 1), 0.5 * i) for i in range(3)]
        for j in range(2)
    ]
    file = write(
        tmp_path / "a.dat",
        ["Shifted", "3", "2", "Trapezoidal Grid used"],
        "Location of electrodes given line-by-line",
        "Line 1",
        lines_of(points[0], ","),
        "Line 2",
        lines_of(points[1], ","),
        "Type of geometric factor (0=horizontal,1=linear)",
        ["1", "2", "2"],
        "0 0 3 1 80",
        "0 0 6 0 90",
        END,
    )
    site = wx.read_ert3d(file)
    assert np.ptp(site.points[:, 2]) == 1.0
    # The distances of this file follow the slope.
    away = np.sqrt(9 + 1 + 0.25)
    assert np.isclose(
        site.data["resistance"].iloc[0], 80 / (2 * np.pi * away)
    )


@pytest.mark.parametrize("compressed", [True, False])
def test_points_anywhere(tmp_path, compressed):
    points = [(0, 0, 5), (2.3, 0.4, 5.5), (4.1, 3.2, 6), (1, 5, 5)]
    listed = []
    for i, point in enumerate(points, 1):
        if compressed:
            listed += lines_of([(i, *point)])
        else:
            listed += [
                f"Point Electrode {i}",
                "Coordinates of electrode",
                *lines_of([point], ","),
            ]
    head = "Compressed format used for point electrodes coordinates"
    file = write(
        tmp_path / "a.dat",
        ["Points", "3,3", "Nonuniform grid", "x"],
        ["0 2 4", "y", "0 2 4", "2"],
        "Point Electrodes outside grid present",
        "Number of point electrodes",
        "4",
        [head] if compressed else [],
        listed,
        "3",
        "0 0 2.3 0.4 10",
        "2.3 0.4 4.1 3.2 20",
        "4.1 3.2 1 5 30",
        END,
    )
    site = wx.read_ert3d(file)
    assert sorted(site.points[:, 2]) == [5, 5, 5.5, 6]


def test_remote_electrodes(tmp_path):
    def make(kind):
        return write(
            tmp_path / f"{kind}.dat",
            grid(4, 3, "2"),
            "Remote electrodes included",
            "C2 remote electrode X, Y, Z location",
            "-25,0,0",
            "P2 remote electrode X, Y, Z location",
            "-24,13,0",
            f"{kind} geometric factor used",
            "11",
            lines_of(pole_pole(4, 3)),
            END,
        )

    near, true = (
        wx.read_ert3d(make(k)) for k in ("Approximate", "Exact")
    )
    assert len(near.points) == 14 and near.remote.sum() == 2
    ratio = true.data["resistance"] / near.data["resistance"]
    # The remote electrodes, 25 m away, change the voltage a little.
    assert 0.01 < np.abs(ratio - 1).max() < 0.05
    # The apparent resistivity is always that of the true places.
    assert np.allclose(true.data["resistivity"], 100)


def test_topography_grid_and_list(tmp_path):
    rows = pole_pole(4, 3)
    head = [*grid(4, 3, "2"), "11", *lines_of(rows)]
    high = np.add.outer(np.arange(3) * 0.1, np.arange(4) * 0.2)
    file = write(
        tmp_path / "a.dat",
        head,
        ["Topography", "1"],
        lines_of(high),
        END,
    )
    site = wx.read_ert3d(file)
    x, y, z = site.points.T
    assert np.allclose(z, 0.2 * x + 0.1 * y, atol=1e-4)
    slope = wx.read_ert3d(
        write(
            tmp_path / "b.dat",
            head,
            ["Topography", "2"],
            lines_of(high),
            END,
        )
    )
    # On a slope, the electrodes are nearer on the map.
    assert np.isclose(np.ptp(slope.points[:, 0]), 3 * np.sqrt(0.96))
    assert "slope" in slope.log[0]
    points = [
        (i, *p, 0.5 * p[0])
        for i, p in enumerate([(0, 0), (3, 0), (0, 2), (3, 2)], 1)
    ]
    listed = wx.read_ert3d(
        write(
            tmp_path / "c.dat",
            head,
            ["Topography", "1", "Topography in unstructured list"],
            ["Number of points in list", "4"],
            "List of topography data points",
            lines_of(points),
            END,
        )
    )
    x, _, z = listed.points.T
    assert np.allclose(z, 0.5 * x, atol=0.06)


@pytest.mark.parametrize(
    ("kind", "unit", "name", "sign"),
    [
        ("Chargeability", "mV/V", "chargeability", 1),
        ("Phase angle", "mrad", "phase", 1),
    ],
)
def test_polarization(tmp_path, kind, unit, name, sign):
    rows = [(*r, 4.0 + i) for i, r in enumerate(pole_pole(4, 3))]
    file = write(
        tmp_path / "a.dat",
        grid(4, 3, "2"),
        "11",
        ["IP present", kind, unit, "0.1,1.0"],
        lines_of(rows),
        END,
    )
    site = wx.read_ert3d(file)
    assert np.isclose(np.abs(site.data[name].iloc[0]), 4.0)


def test_known_ground(tmp_path):
    points = [(x, y, 1.5) for y in range(3) for x in range(4)]
    file = write(
        tmp_path / "a.dat",
        grid(4, 3, "2"),
        "11",
        lines_of(pole_pole(4, 3)),
        ["FIXED REGIONS", "1", "R", "1,0,0.7", "3,2,1.5", "25", "2"],
        ["Sharp layers present", "Number of boundaries", "1"],
        ["Boundary 1 parameters", "Boundary type", "Layer"],
        ["Group weight", "4.0"],
        "Fixed resistivity of model cells above boundary (0=No.1=Yes)",
        ["1", "Resistivity value", "10.0"],
        ["Number of points on boundary", "12"],
        "x and y and z coordinates of pts",
        lines_of(points, ","),
        END,
    )
    known = wx.read_ert3d(file).known
    region, layer = known["zones"]
    assert region.resistivity == 25 and region.depth == (0.7, 1.5)
    assert layer.resistivity == 10 and layer.sharp
    here = np.array([[1.5, 1.0], [1.5, 1.0]])
    assert layer.contains(here, np.array([1.0, 2.0])).tolist() == [
        True,
        False,
    ]
    assert len(known["borders"]) == 1


def test_under_water(tmp_path):
    high = np.tile([0.5, 0, -1, -1.5], (3, 1))
    file = write(
        tmp_path / "a.dat",
        grid(4, 3, "2"),
        "11",
        lines_of(pole_pole(4, 3)),
        ["Topography", "1"],
        lines_of(high),
        ["Underwater survey parameters", "Resistivity of water layer"],
        ["50.0", "Rectangular limits of water layer", "0,0", "3,2"],
        ["Elevation of water surface", "-0.2"],
        ["Type of geometric factor (1=surface,0=exact)", "1"],
        END,
    )
    site = wx.read_ert3d(file)
    assert site.water.resistivity == 50 and site.water.level == -0.2
    assert "6 electrodes are under water" in " ".join(site.log)


def test_old_borehole_format(tmp_path):
    file = write(
        tmp_path / "a.dat",
        grid(3, 3, "12"),
        ["Number of boreholes", "2"],
        ["Borehole 1", "2", "0 0 1", "0 0 2"],
        ["Borehole 2", "2", "2 2 1", "2 2 2"],
        "3",
        "2 0 0 1 2 2 1 99",
        "2 0 0 2 2 2 2 98",
        "2 0 0 0 2 2 2 97",
        END,
    )
    site = wx.read_ert3d(file)
    assert site.buried
    assert sorted(site.electrodes["depth"]) == [0, 1, 1, 2, 2]
    assert np.allclose(site.data["resistivity"], [99, 98, 97])


def test_casings_and_tank(tmp_path):
    file = write(
        tmp_path / "a.dat",
        grid(4, 3, "2"),
        "Long Electrodes Present",
        ["Number of long electrodes", "1", "Long Electrode 1"],
        ["Top Location", "0,0,0", "Bottom Location", "0,0,6"],
        ["Resistivity and cross-sectional area", "0.0001,0.05"],
        "11",
        lines_of(pole_pole(4, 3)),
        END,
    )
    site = wx.read_ert3d(file)
    assert site.casing.max() == 6 and (site.casing > 0).sum() == 1
    file = write(
        tmp_path / "b.dat",
        grid(4, 3, "2"),
        ["Tank Model", "Boundary positions"],
        ["x boundary positions (-x,+x)", "-1,4"],
        ["y boundary positions (-y,+y)", "-1,3"],
        ["z boundary position", "5"],
        "11",
        lines_of([(*r[:4], 1.0) for r in pole_pole(4, 3)]),
        END,
    )
    with pytest.raises(SurveyError):
        # One current electrode alone: it could not go out.
        wx.read_ert3d(file)


def test_several_dates(tmp_path):
    rows = [(*r, 90.0, 80.0) for r in pole_pole(4, 3)]
    rows[4] = (*rows[4][:-1], 0.0)
    file = write(
        tmp_path / "a.dat",
        grid(4, 3, "2"),
        "11",
        ["Time Lapse data", "Time sequence", "0"],
        ["Number of time sets", "3", "Unit", "Hours"],
        ["Second time", "2", "Third time", "24"],
        lines_of(rows),
        END,
    )
    dates = wx.read_ert3d_dates(file)
    assert (
        list(dates) == ["0 Hours", "2 Hours", "24 Hours"][: len(dates)]
    )
    assert np.allclose(dates["2 Hours"].data["resistivity"], 90)


def test_vector_array_gives_two_voltages(tmp_path):
    file = write(
        tmp_path / "a.dat",
        ["Vector", "5", "5", "1", "1", "11", "16"],
        ["Type of data", "0", "1"],
        # C1, C2, then the corner P1, and P2 on both sides of it.
        "4 0 0 1 0 3 3 4 3 3 4 0.02 -0.01",
        END,
    )
    site = wx.read_ert3d(file)
    assert len(site) == 2
    assert site.data["resistance"].tolist() == [0.02, -0.01]
    assert (site.data["m"].nunique(), site.data["n"].nunique()) == (
        1,
        2,
    )


def test_rows_of_a_real_file(tmp_path):
    """Lines of a field file of Yuan et al. (2026), CC BY 4.0.

    Its array is Wenner, but the distances are not all the same, as
    RES3DINV accepts. https://doi.org/10.5281/zenodo.20349858
    """
    rows = """\
0\t0\t45\t0\t15\t0\t30\t0\t50.4167574
0\t0\t45\t0\t30\t0\t36\t0\t81.9232705
0\t0\t27\t0\t6\t0\t9\t0\t18.83558418
9\t45\t63\t45\t27\t45\t45\t45\t57.95947905
3\t45\t66\t45\t24\t45\t45\t45\t52.34917531"""
    head = ["WIPP Line 12, 3D Summer 2024", "26", "16", "3", "3", "1"]
    file = write(tmp_path / "w.dat", head, "5", rows, END, "0")
    site = wx.read_ert3d(file)
    assert len(site) == 5
    assert np.isclose(site.data["resistivity"].iloc[2], 18.83558418)
    # The second one: 30, 15, 36 and 9 m between the electrodes.
    factor = 2 * np.pi / (1 / 30 - 1 / 15 - 1 / 36 + 1 / 9)
    assert np.isclose(site.geometric_factor[1], factor)


def test_error_names_the_line(tmp_path):
    file = write(
        tmp_path / "a.dat", grid(4, 3, "2"), "5", "0 0 1 0 a", END
    )
    with pytest.raises(SurveyError, match="line"):
        wx.read_ert3d(file)
    file = write(tmp_path / "b.dat", grid(4, 3, "9"), "5", END)
    with pytest.raises(SurveyError, match="array number 9"):
        wx.read_ert3d(file)


@pytest.mark.parametrize("kind", ["plain", "holes", "tank", "all"])
def test_write_then_read(tmp_path, kind):
    plan = wx.make_site_survey(rows=4, columns=6, spacing=2)
    if kind == "holes":
        table = plan.electrodes.assign(
            depth=np.where(np.arange(24) % 5 == 0, 1.5, 0)
        )
        plan = wx.SiteSurvey(table, plan.data)
    elif kind == "tank":
        plan = plan.with_tank((-1, 11), (-1, 7), 6)
    elif kind == "all":
        hills = plan.electrodes.assign(
            elevation=0.1 * plan.points[:, 0]
        )
        plan = wx.SiteSurvey(hills, plan.data).with_casings({3: 4.0})
    rng = np.random.default_rng(0)
    values = rng.uniform(0.1, 9, len(plan))
    site = plan.with_data(resistance=values, chargeability=values)
    file = wx.write_ert3d(site, tmp_path / "out.dat")
    back = wx.read_ert3d(file)
    assert np.allclose(back.data["resistance"], values, rtol=1e-6)
    assert np.allclose(back.data["chargeability"], values, rtol=1e-6)
    for name in ("depth", "elevation"):
        assert np.allclose(
            np.sort(back.electrodes[name]),
            np.sort(site.electrodes[name]),
        )
    assert np.allclose(
        back.data["resistivity"], site.data["resistivity"], rtol=1e-5
    )
    assert (back.tank is None) == (kind != "tank")
