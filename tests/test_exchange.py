"""Surveys and models that go to other programs, and come back."""

import importlib.util
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.spatial import cKDTree

import watex as wx
from watex.exceptions import (
    SurveyError,
    ValidationError,
    WatexWarning,
)

PLACES = ["x", "elevation"]


def needs(name):
    return pytest.mark.skipif(
        importlib.util.find_spec(name) is None,
        reason=f"{name} is not installed",
    )


def survey(array="dipole_dipole", hill=True, ip=None, error=True):
    """A line over a zone, with a hill between the electrodes too."""
    plan = wx.make_survey(
        array, n_electrodes=20, spacing=5, separations=range(1, 5)
    )
    if hill:
        x = np.linspace(0, 95, 39)
        plan = plan.with_topography(
            pd.DataFrame(
                {"x": x, "elevation": 90 + 6 * np.sin(x / 20)}
            )
        )
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(300.0)
    zone = mesh.box(x=(40, 60), depth=(2, 40))
    rho[zone] = 40
    more = {}
    if ip == "chargeability":
        more[ip] = np.where(zone, 60.0, 5.0)
    if ip == "phase":
        more[ip] = np.where(zone, -30.0, -2.0)
    line = wx.Ground2D(mesh, rho, **more).simulate(
        plan, noise=0.02, random_state=0
    )
    values = {}
    if error:
        values["error"] = np.linspace(0.01, 0.05, len(line))
    if ip and error:
        values[f"{ip}_error"] = np.linspace(0.2, 1, len(line))
    return line.with_data(**values)


def holes(hill=True):
    """Two boreholes and the ground between them."""
    depths = np.arange(2, 13, 2)
    plan = wx.make_borehole_survey(
        {10: depths, 30: depths}, stations=np.arange(0, 41, 5)
    )
    if hill:
        plan = plan.with_topography(
            pd.DataFrame({"x": [0, 13, 40], "elevation": [50, 54, 51]})
        )
    value = np.linspace(1, 2, len(plan))
    return plan.with_data(resistance=value)


def site(hill=True):
    plan = wx.make_site_survey(rows=4, columns=6, spacing=5)
    if hill:
        east, north = np.meshgrid([0, 8, 25], [0, 7, 15])
        ground = pd.DataFrame(
            {
                "easting": east.ravel(),
                "northing": north.ravel(),
                "elevation": 70 + (east + north).ravel() / 9,
            }
        )
        plan = plan.with_topography(ground)
    rng = np.random.default_rng(0)
    return plan.with_data(
        resistance=100 / plan.geometric_factor,
        error=rng.uniform(0.01, 0.05, len(plan)),
        chargeability=rng.uniform(5, 20, len(plan)),
    )


def in_order(line):
    """One row for each measurement, sorted by its electrodes."""
    frame = line.to_frame()
    names = [
        n
        for n in frame
        if n[:2] in ("a_", "b_", "m_", "n_") or n in "abmn"
    ]
    names = [n for n in names if n[2:] not in ("elevation", "casing")]
    frame = frame.fillna(-999.0)
    frame[names] = frame[names].round(6)
    return frame.sort_values(names, ignore_index=True)


def same(line, back, values=("resistance", "resistivity"), rtol=1e-6):
    first, second = in_order(line), in_order(back)
    assert len(first) == len(second)
    for name in first:
        if name in values or name[0] in "abmn" and "_" in name[:2]:
            np.testing.assert_allclose(
                second[name], first[name], rtol=rtol, atol=1e-6
            )
    for name in "abmn":
        if name in first:
            np.testing.assert_allclose(second[name], first[name])


ALL = ("resistance", "resistivity", "error")


# Files -------------------------------------------------------------


@pytest.mark.parametrize("ending", [".dat", ".ohm", ".data", ".obs"])
@pytest.mark.parametrize("hill", [False, True])
@pytest.mark.parametrize(
    "array", ["wenner", "pole_dipole", "pole_pole", "dipole_dipole"]
)
def test_a_line_comes_back_from_a_file(tmp_path, ending, hill, array):
    line = survey(array, hill)
    file = wx.write_ert(line, tmp_path / f"line{ending}")
    back = wx.read_ert(file)
    same(line, back, ALL)
    np.testing.assert_allclose(back.electrodes, line.electrodes)


@pytest.mark.parametrize("ending", [".dat", ".ohm"])
def test_the_ground_between_the_electrodes_is_kept(tmp_path, ending):
    line = survey()
    back = wx.read_ert(wx.write_ert(line, tmp_path / f"l{ending}"))
    assert len(back.topography) == len(line.topography)
    np.testing.assert_allclose(back.topography, line.topography)


@pytest.mark.parametrize("ending", [".dat", ".ohm"])
@pytest.mark.parametrize("ip", ["chargeability", "phase"])
def test_the_polarization_comes_back(tmp_path, ending, ip):
    line = survey(ip=ip)
    back = wx.read_ert(wx.write_ert(line, tmp_path / f"l{ending}"))
    same(line, back, (*ALL, ip, f"{ip}_error"))


def test_a_phase_of_pygimli_is_polarized(tmp_path):
    file = tmp_path / "line.ohm"
    file.write_text(
        "4\n# x z\n0 0\n1 0\n2 0\n3 0\n2\n# a b m n r ip\n"
        "1 4 2 3 1.5 12\n1 4 2 3 1.5 -2\n"
    )
    line = wx.read_ert(file)
    assert line.data["phase"].tolist() == [-12, 2]
    assert "sign was changed" in " ".join(line.log)


def test_errors_without_those_of_the_ip(tmp_path):
    line = survey(ip="chargeability")
    line.data = line.data.drop(columns="chargeability_error")
    with pytest.warns(WatexWarning, match="without those of the"):
        file = wx.write_ert(line, tmp_path / "line.dat")
    back = wx.read_ert(file)
    assert "error" not in back.data
    same(line, back, ("resistance", "chargeability"))


def test_what_a_res2dinv_file_knows(tmp_path):
    line = survey().with_water(20, level=91)
    line.known["zones"] = [
        {"resistivity": 80, "x": (10, 20), "depth": (1, 4)},
        {
            "resistivity": 9,
            "corners": [(30, 0), (30, 3), (45, 3)],
            "error": 0.05,
        },
    ]
    line.known["borders"] = [[(0, 4), (50, 6), (95, 5)]]
    line.coordinates = pd.DataFrame(
        {
            "x": [0, 95],
            "easting": [5e5, 500095],
            "northing": [7e5, 7e5],
        }
    )
    back = wx.read_ert(wx.write_ert(line, tmp_path / "line.dat"))
    assert back.water == line.water
    first, second = back.known["zones"]
    assert first["x"] == (10, 20) and first["depth"] == (1, 4)
    assert first["error"] == pytest.approx(0.1)
    assert second["corners"] == line.known["zones"][1]["corners"]
    assert second["error"] == pytest.approx(0.05)
    assert back.known["borders"] == line.known["borders"]
    pd.testing.assert_frame_equal(
        back.coordinates, line.coordinates, check_dtype=False
    )
    assert "not all understood" not in " ".join(back.log)
    with pytest.warns(WatexWarning, match="water .* zones .* limits"):
        wx.write_ert(line, tmp_path / "line.ohm")


def test_a_zone_that_res2dinv_can_not_hold(tmp_path):
    line = survey()
    corners = [(10, 0), (10, 3), (15, 5), (20, 3)]
    line.known = {"zones": [{"resistivity": 8, "corners": corners}]}
    with pytest.warns(WatexWarning, match="more than three corners"):
        wx.write_ert(line, tmp_path / "line.dat")


@pytest.mark.parametrize("hill", [False, True])
@pytest.mark.parametrize("ending", [".dat", ".ohm", ".csv", ".obs"])
def test_boreholes_come_back(tmp_path, ending, hill):
    line = holes(hill)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WatexWarning)
        file = wx.write_ert(line, tmp_path / f"holes{ending}")
    known = ending in (".dat", ".ohm") or not hill
    back = wx.read_ert(
        file, topography=None if known else line.topography
    )
    assert back.buried
    np.testing.assert_allclose(
        back.electrodes.sort_values(["x", "depth"])[["x", "depth"]],
        line.electrodes.sort_values(["x", "depth"])[["x", "depth"]],
        atol=1e-6,
    )
    same(line, back)


@pytest.mark.parametrize("ending", [".dat", ".ohm", ".csv", ".obs"])
@pytest.mark.parametrize("hill", [False, True])
def test_a_site_comes_back(tmp_path, ending, hill):
    place = site(hill)
    names = {"resistance", "error", "chargeability"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WatexWarning)
        file = wx.write_ert(place, tmp_path / f"site{ending}")
    if ending == ".obs":
        names -= {"chargeability"}
    back = wx.read_ert3d(file)
    same(place, back, names, rtol=1e-5)
    height = back.electrodes["elevation"].sort_values()
    np.testing.assert_allclose(
        height, place.electrodes["elevation"].sort_values(), atol=1e-6
    )


def test_a_lone_electrode_in_a_borehole_on_a_hill(tmp_path):
    electrodes = pd.DataFrame(
        {
            "easting": [0, 5, 0, 5, 9],
            "northing": [0, 0, 5, 5, 9],
            "elevation": [10, 11, 12, 13, 14],
            "depth": [0, 0, 0, 0, 4.0],
        }
    )
    data = pd.DataFrame(
        {"a": [0, 1], "b": [1, 2], "m": [2, 3], "n": [4, 4]}
    ).assign(resistance=[1.0, 2.0])
    place = wx.SiteSurvey(electrodes, data)
    back = wx.read_ert3d(wx.write_ert(place, tmp_path / "s.ohm"))
    assert back.electrodes["depth"].max() == pytest.approx(4)
    assert back.electrodes["elevation"].max() == pytest.approx(14)


def test_files_that_can_not_be_written(tmp_path):
    line = survey()
    with pytest.raises(ValidationError, match="ends with one of"):
        wx.write_ert(line, tmp_path / "line.txt")
    with pytest.raises(ValidationError, match="read_ert"):
        wx.write_ert("line.dat", tmp_path / "line.ohm")
    with pytest.raises(SurveyError, match="no measurements"):
        wx.write_ert(wx.make_survey("wenner"), tmp_path / "line.dat")
    with pytest.raises(ValidationError, match="SiteSurvey"):
        wx.write_ert3d(line, tmp_path / "line.dat")
    aside = line.to_frame().assign(a_aside=3.0)
    aside = wx.ElectricalSurvey(aside.drop(columns="resistivity"))
    for name in ("line.dat", "line.ohm", "line.obs"):
        with pytest.raises(SurveyError, match="beside the line"):
            wx.write_ert(aside, tmp_path / name)


def test_wrong_files_of_ubc(tmp_path):
    file = tmp_path / "line.obs"
    file.write_text("IPTYPE=1\n0 0 1 0 1\n2 0 3 0 5\n")
    with pytest.raises(SurveyError, match="polarization only"):
        wx.read_ert(file)
    file.write_text("0 0 1 0 2\n2 0 3 0 5\n")
    with pytest.raises(SurveyError, match="not all its values"):
        wx.read_ert(file)
    file.write_text("0 0 0 1 0 0 1\n2 0 0 3 0 0 5\n")
    with pytest.raises(SurveyError, match="read_ert3d"):
        wx.read_ert(file)
    # Without elevations, as DCIP2D writes them too.
    file.write_text(
        "COMMON_CURRENT\n0 1 2 ! A and B\n2 3 .5 .01\n3 4 .2 .01\n"
    )
    line = wx.read_ert(file)
    assert line.data["resistance"].tolist() == [0.5, 0.2]
    assert line.data["error"].tolist() == pytest.approx([0.02, 0.05])
    assert "no elevation" in " ".join(line.log)


def test_a_site_is_not_read_as_a_line(tmp_path):
    file = wx.write_ert(site(), tmp_path / "site.ohm")
    with pytest.raises(SurveyError, match="read_ert3d"):
        wx.read_ert(file)


def test_not_an_object_of_these_packages():
    with pytest.raises(ValidationError, match="object of pyGIMLi"):
        wx.from_pygimli(3)
    with pytest.raises(ValidationError, match="object of SimPEG"):
        wx.from_simpeg(survey())


# pyGIMLi -----------------------------------------------------------


@needs("pygimli")
@pytest.mark.parametrize("hill", [False, True])
@pytest.mark.parametrize("array", ["wenner", "pole_dipole"])
def test_a_line_goes_to_pygimli_and_back(array, hill):
    line = survey(array, hill)
    data = wx.to_pygimli(line)
    np.testing.assert_allclose(
        data["rhoa"], line.data["resistivity"], rtol=1e-6
    )
    back = wx.from_pygimli(data)
    same(line, back, ALL)
    np.testing.assert_allclose(back.topography, line.topography)
    # Every reader accepts it too.
    same(line, wx.read_ert(data), ALL)


@needs("pygimli")
@pytest.mark.parametrize("ip", ["chargeability", "phase"])
def test_the_polarization_goes_to_pygimli(ip):
    line = survey(ip=ip)
    data = wx.to_pygimli(line)
    assert np.median(data["ip"]) > 0
    back = wx.from_pygimli(data, ip=ip)
    same(line, back, (*ALL, ip, f"{ip}_error"))


@needs("pygimli")
def test_boreholes_and_sites_go_to_pygimli():
    for line in (holes(), holes(hill=False)):
        back = wx.from_pygimli(wx.to_pygimli(line))
        assert back.buried
        same(line, back)
    place = site()
    data = wx.to_pygimli(place)
    back = wx.from_pygimli(data, ip="chargeability")
    assert isinstance(back, wx.SiteSurvey)
    same(place, back, ("resistance", "error", "chargeability"))
    assert isinstance(wx.read_ert3d(data), wx.SiteSurvey)


@needs("pygimli")
def test_pygimli_reads_our_files(tmp_path):
    from pygimli.physics import ert

    # It can not read the errors of a file of Res2dinv without IP.
    line = survey()
    line.data = line.data.drop(columns="error")
    for name in ("line.ohm", "line.dat"):
        data = ert.load(str(wx.write_ert(line, tmp_path / name)))
        assert data.size() == len(line)
        # It puts the measurements in another order.
        np.testing.assert_allclose(
            np.sort(data["r"]),
            np.sort(line.data["resistance"]),
            rtol=1e-6,
        )


@needs("pygimli")
def test_a_plan_and_values_that_are_not_valid():
    plan = wx.make_survey("wenner", n_electrodes=12)
    data = wx.to_pygimli(plan)
    back = wx.from_pygimli(data)
    assert len(back) == len(plan) and "resistance" not in back.data
    with pytest.raises(SurveyError, match="no measurements"):
        wx.ERT().fit(data)
    data = wx.to_pygimli(survey())
    valid = np.array(data["valid"])
    valid[:3] = 0
    data["valid"] = valid
    back = wx.from_pygimli(data)
    assert len(back) == data.size() - 3
    assert "3 measurement(s) that are not valid" in " ".join(back.log)


@needs("pygimli")
def test_the_two_inversions_use_the_same_line():
    from pygimli.physics import ert

    line = survey(hill=True)
    manager = ert.ERTManager(wx.to_pygimli(line))
    with pytest.raises(ValidationError, match="no result yet"):
        wx.from_pygimli(manager)
    ours = wx.ERT().fit(manager.data)
    manager.invert(verbose=False)
    assert manager.inv.chi2() < 2
    theirs = wx.from_pygimli(manager, like=ours)
    mesh = ours.mesh_
    zone = mesh.box(x=(45, 55), depth=(4, 10))
    side = mesh.box(x=(10, 30), depth=(4, 10))
    for ground in (theirs, wx.Ground2D(*_model(ours))):
        rho = ground.resistivity
        assert np.median(rho[zone]) < 80 < np.median(rho[side])
    # The section of pyGIMLi explains the data with our calculation.
    apart = np.log(theirs.response(line) / line.data["resistivity"])
    assert np.sqrt(np.mean(apart**2)) < 0.15
    # Without `like`, the cells suit its own survey.
    assert wx.from_pygimli(manager).mesh.n_cells > 100


def _model(ert):
    return ert.mesh_, ert.section_["resistivity"].to_numpy()[
        ert.blocks_.cell
    ]


@needs("pygimli")
def test_a_section_goes_to_pygimli_and_back():
    ip = wx.IP().fit(survey(ip="chargeability"))
    mesh = wx.to_pygimli(ip)
    names = {"resistivity", "chargeability", "coverage"}
    assert names <= set(mesh.dataKeys())
    assert set(mesh.cellMarkers()) == {1, 2}
    back = wx.from_pygimli(mesh, like=ip)
    np.testing.assert_allclose(back.resistivity, _model(ip)[1])
    assert back.chargeability.max() > 20
    with pytest.raises(ValidationError, match="`like`"):
        wx.from_pygimli(mesh)
    with pytest.raises(ValidationError, match="no 'resistivity'"):
        wx.from_pygimli(wx.to_pygimli(ip.mesh_), like=ip)


@needs("pygimli")
def test_pygimli_inverts_on_our_mesh():
    from pygimli.physics import ert

    line = survey()
    mesh = wx.to_pygimli(wx.Mesh2D.from_survey(line, cells=2))
    manager = ert.ERTManager(wx.to_pygimli(line))
    manager.invert(mesh=mesh, verbose=False, maxIter=6)
    assert manager.inv.chi2() < 3


# SimPEG ------------------------------------------------------------


@needs("simpeg")
@pytest.mark.parametrize("hill", [False, True])
@pytest.mark.parametrize(
    "array", ["wenner", "pole_dipole", "pole_pole"]
)
def test_a_line_goes_to_simpeg_and_back(array, hill):
    line = survey(array, hill)
    data = wx.to_simpeg(line)
    assert data.survey.nD == len(line)
    back = wx.from_simpeg(data)
    same(line, back, ALL)
    np.testing.assert_allclose(back.electrodes, line.electrodes)
    same(line, wx.read_ert(data), ALL)


@needs("simpeg")
def test_the_polarization_goes_to_simpeg():
    line = survey(ip="chargeability")
    with pytest.warns(WatexWarning, match="second call"):
        data = wx.to_simpeg(line)
    polar = wx.to_simpeg(line, value="chargeability")
    assert polar.dobs.max() < 0.1
    back = wx.from_simpeg(data, ip=polar)
    same(line, back, (*ALL, "chargeability", "chargeability_error"))
    with pytest.raises(SurveyError, match="chargeability only"):
        wx.from_simpeg(polar)
    with pytest.raises(SurveyError, match="same order"):
        wx.from_simpeg(wx.to_simpeg(survey("wenner")), ip=polar)
    with pytest.raises(SurveyError, match="has a phase"):
        wx.to_simpeg(survey(ip="phase"), value="chargeability")


@needs("simpeg")
def test_boreholes_and_sites_go_to_simpeg():
    line = holes()
    data = wx.to_simpeg(line)
    same(line, wx.from_simpeg(data, topography=line.topography))
    place = site()
    data = wx.to_simpeg(place, value="chargeability")
    with pytest.warns(WatexWarning, match="polarization"):
        volts = wx.to_simpeg(place)
    back = wx.from_simpeg(volts, ip=data)
    same(place, back, ("resistance", "error", "chargeability"))


@needs("simpeg")
def test_simpeg_reads_our_files(tmp_path):
    from simpeg.utils.io_utils import read_dcip2d_ubc, read_dcip3d_ubc

    line = survey("pole_dipole")
    file = str(wx.write_ert(line, tmp_path / "line.obs"))
    with warnings.catch_warnings():
        # An old function of NumPy, in SimPEG.
        warnings.simplefilter("ignore")
        data = read_dcip2d_ubc(file, "volt", "general")
    ours = wx.to_simpeg(line)
    np.testing.assert_allclose(data.dobs, ours.dobs)
    np.testing.assert_allclose(
        data.standard_deviation, ours.standard_deviation, rtol=1e-4
    )
    same(line, wx.from_simpeg(data), ("resistance",))
    place = site()
    with pytest.warns(WatexWarning, match="chargeability"):
        file = str(wx.write_ert(place, tmp_path / "site.obs"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data = read_dcip3d_ubc(file, "volt")
    same(place, wx.from_simpeg(data), ("resistance",))


@needs("simpeg")
def test_other_kinds_of_data_of_simpeg():
    from simpeg import data as simpeg_data
    from simpeg.electromagnetics.static import resistivity as dc

    place = np.array([[0.0, 0], [5, 0], [10, 0], [15, 0]])
    probe = dc.receivers.Dipole(
        place[[1]], place[[2]], data_type="apparent_resistivity"
    )
    source = dc.sources.Dipole([probe], place[0], place[3])
    plan = dc.Survey([source])
    data = simpeg_data.Data(plan, np.array([80.0]), relative_error=0.1)
    line = wx.from_simpeg(data)
    assert line.data["resistivity"].tolist() == [80]
    assert line.data["error"].tolist() == [0.1]
    assert len(wx.from_simpeg(plan)) == 1
    # The voltages of a current of 2 A.
    probe = dc.receivers.Dipole(place[[1]], place[[2]])
    source = dc.sources.Dipole([probe], place[0], place[3], current=2)
    data = simpeg_data.Data(dc.Survey([source]), np.array([3.0]))
    assert wx.from_simpeg(data).data["resistance"].tolist() == [1.5]


@needs("simpeg")
@pytest.mark.parametrize("hill", [False, True])
def test_simpeg_calculates_our_model(hill):
    from simpeg import maps
    from simpeg.electromagnetics.static import resistivity as dc

    line = survey(hill=hill)
    ert = wx.ERT().fit(line)
    mesh, rho = wx.to_simpeg(ert)
    plan = wx.to_simpeg(line).survey
    with warnings.catch_warnings():
        # The solver of equations of SciPy is slow, it says.
        warnings.simplefilter("ignore")
        simulation = dc.Simulation2DNodal(
            mesh, survey=plan, rhoMap=maps.IdentityMap(mesh)
        )
        volts = simulation.dpred(rho)
    data = wx.to_simpeg(line)
    data.dobs = volts
    ours = wx.to_simpeg(line.with_data(resistivity=ert.predicted_))
    # On a hill, the two use another geometric factor.
    limit = 0.1 if hill else 0.03
    apart = np.log(data.dobs / ours.dobs)
    assert np.sqrt(np.mean(apart**2)) < limit


@needs("simpeg")
def test_a_section_comes_from_simpeg():
    import discretize

    line = survey(hill=False)
    mesh = discretize.TensorMesh(
        [np.full(60, 2.0), np.full(30, 1.5)], origin=[-10, -40]
    )
    x, z = mesh.cell_centers.T
    rho = np.where((x > 40) & (x < 60) & (z < -2), 40.0, 300.0)
    active = z < 0
    rho[~active] = 1e8
    for values, name in ((rho, "all"), (rho[active], "active")):
        ground = wx.from_simpeg(mesh, values, active=active, like=line)
        cells = ground.mesh
        inside = cells.box(x=(42, 58), depth=(4, 20))
        assert (ground.resistivity[inside] == 40).all(), name
        assert ground.resistivity.max() == 300
    apart = np.log(ground.response(line) / line.data["resistivity"])
    assert np.sqrt(np.mean(apart**2)) < 0.1
    with pytest.raises(ValidationError, match="more than 0"):
        wx.from_simpeg(mesh, np.log(rho) - 9, like=line)
    with pytest.raises(ValidationError, match="Give the `resist"):
        wx.from_simpeg(mesh, like=line)
    # And our own model comes back as it was.
    ert = wx.ERT().fit(line)
    back = wx.from_simpeg(*wx.to_simpeg(ert), like=ert)
    np.testing.assert_allclose(back.resistivity, _model(ert)[1])


@needs("pygimli")
@needs("simpeg")
def test_a_volume_goes_to_both():
    plan = wx.make_site_survey(rows=5, columns=8, spacing=5)
    clay = wx.KnownVolume(20, easting=(10, 25), depth=(2, 9))
    place = wx.Ground3D(300, zones=[clay]).simulate(
        plan, random_state=0
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = wx.ERT3D(max_iter=2).fit(place)
    block = model.block_
    some = np.isfinite(block.values["resistivity"])
    gimli = wx.to_pygimli(model)
    assert gimli.cellCount() == some.sum()
    size = gimli.cellSizes().array()
    np.testing.assert_allclose(size, block.cell_volume, rtol=1e-6)
    mesh, rho = wx.to_simpeg(model)
    assert np.isfinite(rho).sum() == some.sum()
    np.testing.assert_allclose(
        mesh.cell_volumes, block.cell_volume, rtol=1e-6
    )
    # The same place has the same value in the three.
    ours = block.to_frame().dropna(subset="resistivity")
    names = ["easting", "northing", "elevation"]
    gap, cells = cKDTree(mesh.cell_centers).query(ours[names])
    assert gap.max() < 1e-6
    np.testing.assert_allclose(rho[cells], ours["resistivity"])
    centers = np.array([c.array() for c in gimli.cellCenters()])
    order, same_order = (
        np.lexsort(centers.round(3).T),
        np.lexsort(ours[names].to_numpy().round(3).T),
    )
    np.testing.assert_allclose(
        np.array(gimli["resistivity"])[order],
        ours["resistivity"].to_numpy()[same_order],
    )
    with pytest.raises(ValidationError, match="2D meshes"):
        wx.from_pygimli(gimli, like=survey())
